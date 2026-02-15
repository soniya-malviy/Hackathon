#!/usr/bin/python3

from tqdm import tqdm
from pathlib import Path
from typing import List, Tuple, Dict, Any

from .question_model import QAgent
# from .question_model_llama import QAgent

import random
import json
import re
import logging

logger = logging.getLogger(__name__)


class QuestioningAgent(object):
    r"""Agent responsible for generating questions"""

    def __init__(self, **kwargs):
        self.agent = QAgent(**kwargs)

    def build_inc_samples(self, inc_samples: List[Dict[str, str]], topic: str) -> str:
        r"""
        Build a string of example questions from the provided samples.
        """
        if not inc_samples:
            return ""
        fmt = (
            "EXAMPLE: {}\n"
            "{{\n"
            '  "topic": "{}",\n'
            '  "question": "{}",\n'
            '  "choices": ["A) {}", "B) {}", "C) {}", "D) {}"],\n'
            '  "answer": "{}",\n'
            '  "explanation": "{}"\n'
            "}}"
        )

        sample_str = ""
        for sample in inc_samples:
            question = sample.get("question", "")
            choices = sample.get("choices", [""] * 4)
            answer = sample.get("answer", "")
            explanation = sample.get("explanation", "")
            sample_str += (
                fmt.format(
                    topic, topic.split("/")[-1], question, *choices, answer, explanation
                )
                + "\n\n"
            )
        return sample_str.strip()

    def build_prompt(
        self,
        topic: str,
        wadvsys: bool = True,
        wicl: bool = True,
        inc_samples: List[Dict[str, str]] | None = None,
    ) -> Tuple[str, str]:
        """Generate an MCQ based question on given topic with specified difficulty"""

        if wadvsys:
            sys_prompt = """
            You are an **expert-level examiner** with deep expertise in designing for the **Quantitative Aptitude and Analytical Reasoning** sections . generate easy to moderate level questions
            Think step by step to generate the question and solve the same, but only output the final answer. Do not show your thinking process.
            **Please DO NOT reveal the solution steps or any intermediate reasoning.**
            Return ONLY a single valid JSON object. Do NOT output multiple questions. Do NOT wrap in markdown fences.
            """
        else:
            sys_prompt = (
                "You are an examiner tasked with creating easy to moderate multiple-choice questions which you already know answer of. "
                "Return ONLY a single valid JSON object. No markdown fences."
            )

        tmpl = (
            "Generate  MCQ on topic: {0}.\n\n"
            "**CRITICAL REQUIREMENTS:**\n"
            '1.  **Topic Alignment**: The "question" must be strictly relevant to the topic: {1}.\n'
            "2.  **Question Quality**: The question must be correct from your training data, clear, and test deep conceptual understanding. Avoid trivial or ambiguous questions.\n"
            '3.  **Choices (4 total)**: Generate exactly FOUR multiple-choice options. '
            'First determine the single correct answer internally, then construct the remaining three options as highly plausible distractors. Do not create duplicate options.\n'
            "4.  **Single Correct Answer**: Ensure that single option is only factually correct.\n"
            "5.  **Plausible Distractors**: The other three options must be UNIQUE, highly plausible, and based on common misconceptions related to the topic.\n"
            '6.  **Answer Key**: The "answer" field in the JSON should contain ONLY the correct option letter.\n'
            '7.  **Explanation**: The "explanation" field provides a concise (under 100 words) and clear justification for why the correct answer is correct.\n\n'
            "Before finalizing the answer, internally solve the question step-by-step and verify that:\n"
            "• the relationship, numerical result, or logical conclusion is correct,\n"
            "• the explanation matches the derived answer exactly,\n"
            "• no alternative interpretation makes another option correct.\n"
            "If any mismatch is found, recompute and correct the answer before producing the final JSON.\n\n"
            "{5}"
            "RESPONSE FORMAT: Return ONLY ONE valid JSON object. Do NOT generate multiple questions. Do NOT wrap in ```json``` fences.\n\n"
            "EXAMPLE: {6}\n"
            "{{\n"
            '  "topic": "{7}",\n'
            '  "question": "...",\n'
            '  "choices": ["A) ...", "B) ...", "C) ...", "D) ..."],\n'
            '  "answer": "{8}",\n'
            '  "explanation": "Provide a brief explanation why {9} is correct within 100 words."\n'
            "}}"
        )

        # Remove model's preferential bias for options
        correct_option = random.choice(["A", "B", "C", "D"])
        distractors = ", ".join(
            [opt for opt in ["A", "B", "C", "D"] if opt != correct_option]
        )

        if wicl:
            inc_samples_ex = self.build_inc_samples(inc_samples, topic)
        else:
            inc_samples_ex = ""
        prompt = tmpl.format(
            topic,
            topic,
            correct_option,
            distractors,
            correct_option,
            inc_samples_ex,
            topic,
            topic.split("/")[-1],
            correct_option,
            correct_option,
        )

        return prompt, sys_prompt

    # -------------------------------------------------------------------------
    # Robust JSON cleaning — handles all the garbage the model outputs
    # -------------------------------------------------------------------------
    @staticmethod
    def clean_llm_json(text: str) -> str:
        """
        Clean raw LLM output to extract valid JSON.
        Handles: ```json fences, multiple JSON objects, trailing text, etc.
        """
        text = text.strip()

        # Remove ALL markdown code fences (```json, ```, etc.)
        text = re.sub(r"```(?:json)?", "", text).strip()

        return text

    @staticmethod
    def extract_first_json(text: str) -> dict | None:
        """
        Extract the FIRST valid JSON object from text that may contain
        multiple JSON objects, markdown fences, error messages, etc.

        This is the key fix — the model often outputs multiple questions
        in one response. We only want the FIRST complete one.
        """
        text = text.strip()

        # 1. Try direct parse (best case: clean output)
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return QuestioningAgent.clean_question_data(obj)
        except json.JSONDecodeError:
            pass

        # 2. Strip markdown fences first, then try
        cleaned = re.sub(r"```(?:json)?\s*", "", text).strip().rstrip("`")
        try:
            obj = json.loads(cleaned)
            if isinstance(obj, dict):
                return QuestioningAgent.clean_question_data(obj)
        except json.JSONDecodeError:
            pass

        # 3. Find ALL { ... } blocks using brace-matching and return
        #    the first one that parses as valid JSON with required keys
        result = QuestioningAgent._extract_json_by_braces(cleaned)
        if result:
            return QuestioningAgent.clean_question_data(result)

        # 4. Last resort: try on original text too
        result = QuestioningAgent._extract_json_by_braces(text)
        if result:
            return QuestioningAgent.clean_question_data(result)

        return None

    @staticmethod
    def clean_question_data(q: dict) -> dict:
        """
        Clean up a parsed question dict:
        1. Remove duplicate option labels from choices:  "A) A) text" -> "A) text"
        2. Remove inline choices embedded in the question text
        3. Normalise answer to single letter
        """
        # --- Fix duplicate choice labels: "A) A) text" -> "A) text" ---
        if "choices" in q and isinstance(q["choices"], list):
            cleaned_choices = []
            for choice in q["choices"]:
                if isinstance(choice, str):
                    # Match patterns like "A) A) text" or "B) B) text"
                    choice = re.sub(
                        r'^([A-Da-d]\))\s*\1\s*',  # e.g. "A) A) " -> "A) "
                        r'\1 ',
                        choice.strip()
                    )
                    # Also handle "A) A) " with different case
                    choice = re.sub(
                        r'^([A-Da-d]\))\s*[A-Da-d]\)\s*',
                        r'\1 ',
                        choice.strip()
                    )
                cleaned_choices.append(choice)
            q["choices"] = cleaned_choices

        # --- Remove choices embedded in the question text ---
        if "question" in q and isinstance(q["question"], str):
            # Remove trailing options like: \nA) Some text\nB) Other text\nC) ...\nD) ...
            # Pattern: from the first \nA) to the end
            q["question"] = re.sub(
                r'\n\s*A\).*$',
                '',
                q["question"],
                flags=re.DOTALL
            ).strip()

        # --- Normalise answer to single uppercase letter ---
        if "answer" in q and isinstance(q["answer"], str):
            ans = q["answer"].strip()
            if ans and ans[0].upper() in "ABCD":
                q["answer"] = ans[0].upper()

        return q

    @staticmethod
    def _extract_json_by_braces(text: str) -> dict | None:
        """
        Walk through text, find balanced { } blocks, and return the first
        one that is valid JSON with the required question keys.
        """
        i = 0
        while i < len(text):
            if text[i] == "{":
                # Find the matching closing brace
                depth = 0
                start = i
                for j in range(i, len(text)):
                    if text[j] == "{":
                        depth += 1
                    elif text[j] == "}":
                        depth -= 1
                    if depth == 0:
                        candidate = text[start : j + 1]
                        try:
                            obj = json.loads(candidate)
                            if isinstance(obj, dict) and "question" in obj:
                                return obj
                        except json.JSONDecodeError:
                            pass
                        break
                i = j + 1 if depth == 0 else i + 1
            else:
                i += 1
        return None

    def generate_question(
        self,
        topic: Tuple[str, str] | List[Tuple[str, str]],
        wadvsys: bool,
        wicl: bool,
        inc_samples: Dict[str, List[Dict[str, str]]] | None,
        **gen_kwargs,
    ) -> Tuple[List[str], int | None, float | None]:
        """Generate a question prompt for the LLM"""
        if isinstance(topic, list):
            prompt = []
            for t in topic:
                p, sp = self.build_prompt(
                    f"{t[0]}/{t[1]}", wadvsys, wicl,
                    inc_samples.get(t[1]) if inc_samples else None,
                )
                prompt.append(p)
        else:
            prompt, sp = self.build_prompt(
                f"{topic[0]}/{topic[1]}", wadvsys, wicl,
                inc_samples.get(topic[1]) if inc_samples else None,
            )

        resp, tl, gt = self.agent.generate_response(prompt, sp, **gen_kwargs)

        if (
            isinstance(resp, list) and all(isinstance(r, str) for r in resp)
        ) or isinstance(resp, str):
            return resp, tl, gt
        else:
            # FIX: was returning malformed 5-element tuple
            if isinstance(resp, list):
                return [""] * len(resp), tl, gt
            return "", tl, gt

    def generate_batches(
        self,
        num_questions: int,
        topics: Dict[str, List[str]],
        batch_size: int = 5,
        wadvsys: bool = True,
        wicl: bool = True,
        inc_samples: Dict[str, List[Dict[str, str]]] | None = None,
        **kwargs,
    ) -> Tuple[List[str], List[int | None], List[float | None]]:
        r"""
        Generate questions in batches
        """
        extended_topics = self.populate_topics(topics, num_questions)
        questions = []
        tls, gts = [], []
        total_batches = (len(extended_topics) + batch_size - 1) // batch_size
        pbar = tqdm(total=total_batches, desc="STEPS: ")

        for i in range(0, len(extended_topics), batch_size):
            batch_topics = extended_topics[i : i + batch_size]
            batch_questions = self.generate_question(
                batch_topics, wadvsys, wicl, inc_samples, **kwargs
            )
            if isinstance(batch_questions[0], list):
                questions.extend(batch_questions[0])
            else:
                questions.append(batch_questions[0])
            tls.append(batch_questions[1])
            gts.append(batch_questions[2])
            pbar.update(1)

        # FIX: removed duplicate last-batch processing that was in original code
        pbar.close()
        return questions, tls, gts

    def count_tokens_q(self, text: str) -> int:
        """Count the number of tokens using model.tokenizer"""
        if not hasattr(self.agent, "tokenizer"):
            raise AttributeError("The agent does not have a tokenizer attribute.")
        return len(self.agent.tokenizer.encode(text, add_special_tokens=False))

    @staticmethod
    def _normalise_answer(ans: str) -> str:
        """Normalise answer to a single uppercase letter A-D."""
        if not isinstance(ans, str) or not ans:
            return ans
        letter = ans.strip()[0].upper()
        return letter if letter in "ABCD" else ans

    @staticmethod
    def _choices_are_unique(choices: list) -> bool:
        """Check that all 4 choice *texts* (ignoring label) are distinct."""
        texts = []
        for c in choices:
            # Strip the "A) " prefix to compare content
            t = re.sub(r'^[A-Da-d]\)\s*', '', c.strip()).strip().lower()
            texts.append(t)
        return len(set(texts)) == 4

    def filter_questions(
        self, questions: List[str | Dict[str, str | Any]]
    ) -> List[Dict[str, str | Any]]:
        def basic_checks(q2: Dict[str, str]) -> bool:
            # check required keys
            required_keys = ["topic", "question", "choices", "answer"]
            if all((key in q2) for key in required_keys):
                # check choices format
                checks = all(
                    isinstance(choice, str)
                    and len(choice) > 2
                    and choice[0].upper() in "ABCD"
                    for choice in q2["choices"]
                )
                if (
                    isinstance(q2["choices"], list)
                    and len(q2["choices"]) == 4
                    and checks
                ):
                    # ── NEW: reject duplicate choices ──
                    if not self._choices_are_unique(q2["choices"]):
                        return False
                    # Check token length
                    check_len = sum(
                        self.count_tokens_q(q2[k]) for k in ["question", "answer"]
                    )
                    check_len += (
                        sum(self.count_tokens_q(choice) for choice in q2["choices"])
                        - 15
                    )
                    if check_len < 130:
                        if (
                            check_len
                            + self.count_tokens_q(q2.get("explanation", "None"))
                            <= 1024
                        ):
                            if isinstance(q2["answer"], str):
                                return True
            return False

        correct_format_question = []
        seen_questions = set()  # ── NEW: deduplication set ──
        for i, q in enumerate(questions):
            if isinstance(q, dict):
                # Clean the data before checking
                q = self.clean_question_data(q)
                q["answer"] = self._normalise_answer(q.get("answer", ""))
                if basic_checks(q):
                    # ── Dedup by question text ──
                    q_text = q["question"].strip().lower()
                    if q_text in seen_questions:
                        print(f"Skipping duplicate question at index {i}")
                        continue
                    seen_questions.add(q_text)
                    correct_format_question.append(q)
            elif isinstance(q, str):
                parsed = self.extract_first_json(q)
                if parsed is not None:
                    parsed["answer"] = self._normalise_answer(parsed.get("answer", ""))
                if parsed is not None and basic_checks(parsed):
                    q_text = parsed["question"].strip().lower()
                    if q_text in seen_questions:
                        print(f"Skipping duplicate question at index {i}")
                        continue
                    seen_questions.add(q_text)
                    correct_format_question.append(parsed)
                else:
                    print(f"Skipping invalid question at index {i}")
            else:
                continue
        if len(correct_format_question) >= 0.5 * len(questions):
            return correct_format_question
        return list()

    def save_questions(self, questions: Any, file_path: str | Path) -> None:
        """Save generated questions to a JSON file"""
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "w") as f:
            json.dump(questions, f, indent=4)

    def populate_topics(
        self, topics: Dict[str, List[str]], num_questions: int
    ) -> List[str]:
        """Populate topics with BALANCED coverage across all categories.
        
        Uses round-robin across topic categories so all 4 AAIPL categories
        get equal representation, then shuffles for prompt diversity.
        """
        if not isinstance(topics, dict):
            raise ValueError(
                "Topics must be a dictionary with topic names as keys and lists of subtopics as values."
            )
        all_subtopics = [(t, st) for t, sublist in topics.items() for st in sublist]
        if not all_subtopics:
            raise ValueError("No subtopics found in the provided topics dictionary.")

        # ── Round-robin across categories for balanced coverage ──
        categories = list(topics.keys())
        selected_topics = []
        cat_idx = 0
        while len(selected_topics) < num_questions:
            cat = categories[cat_idx % len(categories)]
            subtopics = topics[cat]
            if subtopics:
                st = random.choice(subtopics)
                selected_topics.append((cat, st))
            cat_idx += 1
        random.shuffle(selected_topics)
        return selected_topics

    @staticmethod
    def load_icl_samples(file_path: str | Path) -> Dict[str, List[Dict[str, str]]]:
        """Load in-context learning samples from a JSON file"""
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File {file_path} does not exist.")
        with open(file_path, "r") as f:
            samples = json.load(f)
        if not isinstance(samples, dict):
            raise ValueError("Samples must be inside dictionary.")
        return samples


# Example usage
if __name__ == "__main__":
    import argparse
    import yaml

    # ++++++++++++++++++++++++++
    # Run: python -m agents.question_agent --num_questions 20 --output_file outputs/questions.json --batch_size 5 --verbose
    # ++++++++++++++++++++++++++

    argparser = argparse.ArgumentParser(
        description="Generate questions using the QuestioningAgent."
    )
    argparser.add_argument(
        "--num_questions",
        type=int,
        default=20,
        help="Total number of questions to generate.",
    )
    argparser.add_argument(
        "--output_file",
        type=str,
        default="outputs/questions.json",
        help="Output file name to save the generated questions.",
    )
    argparser.add_argument(
        "--batch_size", type=int, default=5, help="Batch size for generating questions."
    )
    argparser.add_argument(
        "--verbose", action="store_true", help="Enable verbose output for debugging."
    )
    args = argparser.parse_args()

    inc_samples = QuestioningAgent.load_icl_samples("assets/topics_example.json")

    # Load topics.json file.
    with open("assets/topics.json") as f:
        topics = json.load(f)

    agent = QuestioningAgent()
    # Lower max_new_tokens to ~400 to prevent model from generating MULTIPLE
    # questions in one response. One question JSON is typically 200-350 tokens.
    gen_kwargs = {
        "tgps_show": True,
        "max_new_tokens": 400,
        "temperature": 0.1,
        "top_p": 0.9,
        "do_sample": True,
    }
    with open("qgen.yaml", "r") as f:
        yaml_cfg = yaml.safe_load(f)
        if isinstance(yaml_cfg, dict):
            gen_kwargs.update(yaml_cfg)

    question, tls, gts = agent.generate_batches(
        num_questions=args.num_questions,
        topics=topics,
        batch_size=args.batch_size,
        wadvsys=True,
        wicl=True,
        inc_samples=inc_samples,
        **gen_kwargs,
    )
    print(f"Generated {len(question)} raw responses!")
    if args.verbose:
        for q in question:
            print(q, flush=True)
        print("\n" + "=" * 50 + "\n\n")
        if gen_kwargs.get("tgps_show", False):
            print("Time taken per batch generation:", gts)
            print("Tokens generated per batch:", tls)
            print(
                f"Total Time Taken: {sum(gts):.3f} seconds; Total Tokens: {sum(tls)}; TGPS: {sum(tls)/sum(gts):.3f} seconds\n\n"
            )
        print("\n" + "+" * 50 + "\n")

    # ── Post-process: extract clean JSON from each raw response ──
    ques = []
    for idx, q in enumerate(question):
        # Step 1: Try our robust JSON extractor (handles fences, multi-JSON, etc.)
        parsed = QuestioningAgent.extract_first_json(q) if isinstance(q, str) else q

        if parsed is not None and isinstance(parsed, dict):
            ques.append(parsed)
            continue

        # Step 2: If regex extraction failed, use LLM self-reflection as last resort
        print(f"⚠ Could not parse question {idx}, trying LLM extraction...")
        prompt = (
            "Extract **ONLY** the topic, question, choices, answer, and explanation "
            "from the following text. Return ONLY a valid JSON object, no markdown.\n\n"
            f"String:\n{q}\n\n"
            "Required format:\n"
            "{{\n"
            '  "topic": "...",\n'
            '  "question": "...",\n'
            '  "choices": ["A) ...", "B) ...", "C) ...", "D) ..."],\n'
            '  "answer": "Only the option letter (A, B, C, or D)",\n'
            '  "explanation": "..."\n'
            "}}"
        )
        resp, _, _ = agent.agent.generate_response(
            prompt,
            "You are an expert JSON extractor. Return only valid JSON, no markdown.",
            max_new_tokens=512,
            temperature=0.0,
            do_sample=False,
        )
        # Handle tuple return from generate_response
        if isinstance(resp, (list, tuple)):
            resp = resp[0] if resp else ""

        # Try to extract JSON from the LLM's response too
        extracted = QuestioningAgent.extract_first_json(resp) if isinstance(resp, str) else resp
        if extracted is not None and isinstance(extracted, dict):
            ques.append(extracted)
        else:
            print(f"✗ Failed to extract JSON for question {idx}, skipping.")
            ques.append(q)  # Keep raw as fallback

    # Save the questions
    agent.save_questions(ques, args.output_file)
    filtered_file_name = args.output_file.replace(
        "questions.json", "filtered_questions.json"
    )
    filtered = agent.filter_questions(ques)
    agent.save_questions(filtered, filtered_file_name)
    print(f"\nSaved {len(ques)} questions to {args.output_file}")
    print(f"Saved {len(filtered)} filtered questions to {filtered_file_name}")
