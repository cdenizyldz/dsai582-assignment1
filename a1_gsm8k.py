"""DSAI 582 - Assignment 1
Can Deniz Yildiz (2026705036)

Qwen2.5-0.5B-Instruct (frozen weights) on GSM8K (main):
  Q1: zero-shot, four-shot, self-consistency (4 samples, majority vote),
      initial solution + one reflection/revision call.
  Q2: tool-using agent with a restricted calculator (max 3 calls / question).

Splits (1-based, as in the brief):
  development   = train examples 1-10
  demonstrations= train examples 11-14 (four-shot / agent examples)
  final test    = test examples 1-30
Reference solutions are only used by score(); they never enter a prompt.

Usage:
  python a1_gsm8k.py --split dev   # prompt checks on the 10 development questions
  python a1_gsm8k.py --split test  # final evaluation on the 30 test questions
Outputs go to results/<split>/ (one JSONL per method + summary.json + summary.md).
"""
import argparse
import ast
import json
import math
import operator
import os
import re
import time
from collections import Counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 512          # chain-of-thought methods
AGENT_MAX_NEW_TOKENS = 256    # one agent turn
MAX_CALC_CALLS = 3
SC_SAMPLES = 4
SC_TEMPERATURE = 0.7
SC_TOP_P = 0.95
SEED = 2026705036

# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def load_gsm8k():
    """Returns (train, test) as lists of {'question', 'answer'} in the official order."""
    try:
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main")
        return list(ds["train"]), list(ds["test"])
    except Exception as e:  # offline fallback: the jsonl files of openai/grade-school-math
        print("datasets unavailable, falling back to local jsonl:", e)
        here = os.path.dirname(os.path.abspath(__file__))
        def read(name):
            with open(os.path.join(here, "data", name)) as f:
                return [json.loads(l) for l in f]
        return read("train.jsonl"), read("test.jsonl")


def gold_answer(answer_text):
    return answer_text.split("####")[-1].strip().replace(",", "")


def clean_solution(answer_text):
    """GSM8K reference solution -> natural chain of thought ending in 'The answer is N.'
    Used ONLY for the four demonstration examples (train 11-14)."""
    body, final = answer_text.split("####")
    body = re.sub(r"<<[^>]*>>", "", body).strip()
    return f"{body}\nThe answer is {final.strip()}."

# ----------------------------------------------------------------------------
# Answer extraction and scoring
# ----------------------------------------------------------------------------

NUM = r"-?\d[\d,]*(?:\.\d+)?"


def to_number(s):
    if s is None:
        return None
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        x = float(s)
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def extract_answer(text):
    """Prefer 'The answer is N' / 'ANSWER: N'; otherwise the last number in the text."""
    for pat in (r"[Tt]he (?:final )?answer is[:\s]*\$?\s*(" + NUM + ")",
                r"ANSWER:\s*\$?\s*(" + NUM + ")",
                r"\\boxed\{\s*\$?(" + NUM + r")"):
        m = re.findall(pat, text)
        if m:
            return to_number(m[-1])
    m = re.findall(NUM, text)
    return to_number(m[-1]) if m else None


def same(pred, gold):
    return pred is not None and abs(pred - float(gold)) < 1e-6


def majority(preds):
    """Majority vote over extracted answers; ties go to the answer that appeared first."""
    valid = [p for p in preds if p is not None]
    if not valid:
        return None
    counts = Counter(valid)
    best = max(counts.values())
    for p in valid:
        if counts[p] == best:
            return p

# ----------------------------------------------------------------------------
# Prompts (fixed after the development run; see report)
# ----------------------------------------------------------------------------

SYSTEM = "You are a careful math tutor. Solve grade-school math word problems."
INSTRUCTION = ("Solve the following problem step by step. "
               "End your response with a final line of the form 'The answer is N.' "
               "where N is a single number.\n\nQuestion: {q}")


def msgs_zero_shot(q):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": INSTRUCTION.format(q=q)}]


def msgs_four_shot(q, demos):
    m = [{"role": "system", "content": SYSTEM}]
    for d in demos:
        m.append({"role": "user", "content": INSTRUCTION.format(q=d["question"])})
        m.append({"role": "assistant", "content": clean_solution(d["answer"])})
    m.append({"role": "user", "content": INSTRUCTION.format(q=q)})
    return m


REVISE = ("Here is a math problem and a proposed solution.\n\n"
          "Question: {q}\n\nProposed solution:\n{s}\n\n"
          "Check the proposed solution step by step: does it use every quantity in the "
          "question correctly, answer exactly what is asked, and is each calculation right? "
          "If you find a mistake, write a corrected solution. If it is correct, briefly "
          "confirm it. End your response with a final line of the form 'The answer is N.'")


def msgs_revise(q, initial):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": REVISE.format(q=q, s=initial)}]

# --- agent -------------------------------------------------------------------

AGENT_SYSTEM = (
    "You solve grade-school math word problems with a calculator tool.\n"
    "Rules:\n"
    "1. First write one or two short sentences that name the quantities you need.\n"
    "2. Then call the calculator with ONE line:  CALC: <assignments separated by ';'>\n"
    "   Example: CALC: may = 48 / 2; total = 48 + may\n"
    "   Allowed: numbers, variable names, + - * / // % ** and parentheses. No words or units.\n"
    "3. Stop after the CALC line. The tool replies with RESULT: ... or ERROR: ...\n"
    "4. You may call the calculator at most 3 times per problem.\n"
    "5. When you know the result, write the final line:  ANSWER: <number>")

# v2 (after the development run showed that the model mostly answered in prose and
# never called the tool): one extra rule and a format reminder, see run_agent().
AGENT_SYSTEM_V2 = AGENT_SYSTEM.replace(
    "1. First write one or two short sentences",
    "0. Never do arithmetic yourself: every calculation goes through CALC, so your first reply\n"
    "   must end with a CALC line. Use plain numbers only (no units, no $, no times like 5:00 PM).\n"
    "1. First write one or two short sentences")
FORMAT_REMINDER = ("FORMAT ERROR: you did not call the calculator. Do not compute in prose. "
                   "Write one or two short sentences and then ONE line  CALC: <assignments>  "
                   "using the numbers from the question.")
MAX_FORMAT_REMINDERS = 1

# Agent demonstrations: the same four training examples (11-14), rewritten by hand
# into the tool format. Each is a list of (assistant_turn, tool_reply) pairs.
AGENT_DEMOS = [
    [("Let S be the people on the first ship; the ships had S, 2S and 4S people, so 7S = 847.\n"
      "CALC: S = 847 / 7", "RESULT: S = 121"),
     ("ANSWER: 121", None)],
    [("He needs the shoe price plus change, minus allowance and mowing income, then divide by the shoveling price.\n"
      "CALC: saved = 95 + 15; allowance = 3 * 5; mowing = 4 * 15; shovel_money = saved - allowance - mowing; driveways = shovel_money / 7",
      "RESULT: saved = 110; allowance = 15; mowing = 60; shovel_money = 35; driveways = 5"),
     ("ANSWER: 5", None)],
    [("Coconut trees are 5 less than half of 60; add the mango trees.\n"
      "CALC: coconut = 60 / 2 - 5; total = 60 + coconut", "RESULT: coconut = 25; total = 85"),
     ("ANSWER: 85", None)],
    [("Cheddar costs 10, cream cheese half of that, cold cuts twice that; add all three.\n"
      "CALC: cream = 10 / 2; cold = 10 * 2; total = 10 + cream + cold",
      "RESULT: cream = 5; cold = 20; total = 35"),
     ("ANSWER: 35", None)],
]


def agent_base_messages(demos, version="v1"):
    m = [{"role": "system", "content": AGENT_SYSTEM if version == "v1" else AGENT_SYSTEM_V2}]
    for d, turns in zip(demos, AGENT_DEMOS):
        m.append({"role": "user", "content": "Question: " + d["question"]})
        for a, tool in turns:
            m.append({"role": "assistant", "content": a})
            if tool is not None:
                m.append({"role": "user", "content": tool})
    return m

# ----------------------------------------------------------------------------
# Restricted calculator (AST whitelist; no eval/exec)
# ----------------------------------------------------------------------------

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod, ast.Pow: operator.pow}
_UN = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,30}$")


class CalcError(Exception):
    pass


def _eval(node, env):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise CalcError(f"unknown variable '{node.id}'")
        return env[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        a, b = _eval(node.left, env), _eval(node.right, env)
        if isinstance(node.op, ast.Pow) and (abs(b) > 10 or abs(a) > 1e6):
            raise CalcError("exponent too large")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and b == 0:
            raise CalcError("division by zero")
        return _BIN[type(node.op)](a, b)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UN:
        return _UN[type(node.op)](_eval(node.operand, env))
    raise CalcError(f"unsupported syntax: {type(node).__name__}")


def fmt(x):
    if isinstance(x, float) and x.is_integer():
        x = int(x)
    return f"{x:.6g}" if isinstance(x, float) else str(x)


def calculator(line, env, hint=False):
    """Evaluates 'a = 1 + 2; b = a * 3' (or bare expressions). Updates env.
    Returns the observation string sent back to the model. hint=True (agent v2) appends the
    allowed syntax to error messages."""
    line = line.replace("×", "*").replace("÷", "/").replace("^", "**").replace("$", "")
    line = re.sub(r"(?<=\d),(?=\d{3}\b)", "", line)      # 1,000 -> 1000
    out = []
    try:
        for k, part in enumerate(p.strip() for p in line.split(";")):
            if not part:
                continue
            if len(part) > 200:
                raise CalcError("expression too long")
            if "=" in part and "==" not in part:
                name, expr = (s.strip() for s in part.split("=", 1))
                if not _NAME.match(name):
                    raise CalcError(f"bad variable name '{name}'")
            else:
                name, expr = f"r{k + 1}", part
            tree = ast.parse(expr, mode="eval")
            val = _eval(tree.body, env)
            if abs(val) > 1e15:
                raise CalcError("result too large")
            env[name] = val
            out.append(f"{name} = {fmt(val)}")
    except (CalcError, SyntaxError, ValueError, TypeError, OverflowError) as e:
        msg = e.msg if isinstance(e, SyntaxError) else str(e)
        done = ("; ".join(out) + "; ") if out else ""
        hint_txt = ". Use only numbers, defined variable names and + - * / // % ** ( )." if hint else ""
        return False, f"ERROR: {done}could not evaluate '{part}': {msg}{hint_txt}"
    if not out:
        return False, "ERROR: empty expression"
    return True, "RESULT: " + "; ".join(out)

# ----------------------------------------------------------------------------
# Model wrapper
# ----------------------------------------------------------------------------

class LM:
    def __init__(self):
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        dtype = torch.float16 if dev == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(MODEL_ID)
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype).to(dev).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)          # frozen weights
        self.dev = dev
        self.stop_ids = {self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|im_end|>"),
                         self.tok.convert_tokens_to_ids("<|endoftext|>")}
        print(f"model on {dev} ({dtype})")

    def _count(self, ids):
        n = 0
        for t in ids:
            n += 1
            if t in self.stop_ids:
                break
        return n

    @torch.no_grad()
    def generate(self, batch_msgs, sample=False, n=1, max_new_tokens=MAX_NEW_TOKENS,
                 stop_strings=None, bs=16):
        """Returns list (per prompt) of lists (per sample) of (text, generated_token_count)."""
        results = []
        for i in range(0, len(batch_msgs), bs):
            chunk = batch_msgs[i:i + bs]
            prompts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                       for m in chunk]
            enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.dev)
            kw = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id,
                      num_return_sequences=n)
            if sample:
                kw.update(do_sample=True, temperature=SC_TEMPERATURE, top_p=SC_TOP_P, top_k=0)
            else:
                kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
            if stop_strings:
                kw.update(stop_strings=stop_strings, tokenizer=self.tok)
            out = self.model.generate(**enc, **kw)
            gen = out[:, enc["input_ids"].shape[1]:].tolist()
            for j in range(len(chunk)):
                group = []
                for k in range(n):
                    ids = gen[j * n + k]
                    cnt = self._count(ids)
                    text = self.tok.decode(ids[:cnt], skip_special_tokens=True)
                    group.append((text.strip(), cnt))
                results.append(group)
        return results

# ----------------------------------------------------------------------------
# Methods
# ----------------------------------------------------------------------------

def run_zero_shot(lm, items, demos):
    outs = lm.generate([msgs_zero_shot(x["question"]) for x in items])
    return [dict(outputs=[o[0][0]], pred=extract_answer(o[0][0]), tokens=o[0][1], calls=1) for o in outs]


def run_four_shot(lm, items, demos):
    outs = lm.generate([msgs_four_shot(x["question"], demos) for x in items])
    return [dict(outputs=[o[0][0]], pred=extract_answer(o[0][0]), tokens=o[0][1], calls=1) for o in outs]


def run_self_consistency(lm, items, demos):
    torch.manual_seed(SEED)
    outs = lm.generate([msgs_four_shot(x["question"], demos) for x in items],
                       sample=True, n=SC_SAMPLES, bs=8)
    res = []
    for o in outs:
        preds = [extract_answer(t) for t, _ in o]
        res.append(dict(outputs=[t for t, _ in o], sample_preds=preds, pred=majority(preds),
                        tokens=sum(c for _, c in o), calls=SC_SAMPLES))
    return res


def run_reflection(lm, items, demos, initial):
    """initial = results of run_four_shot (greedy, deterministic) reused as the first call."""
    outs = lm.generate([msgs_revise(x["question"], ini["outputs"][0]) for x, ini in zip(items, initial)])
    res = []
    for ini, o in zip(initial, outs):
        rev = o[0][0]
        p = extract_answer(rev)
        res.append(dict(outputs=[ini["outputs"][0], rev], initial_pred=ini["pred"],
                        pred=p if p is not None else ini["pred"],
                        tokens=ini["tokens"] + o[0][1], calls=2))
    return res


CALC_RE = re.compile(r"CALC:\s*(.+)")
ANS_RE = re.compile(r"ANSWER:\s*\$?\s*(" + NUM + ")")


def run_agent(lm, items, demos, version="v1"):
    base = agent_base_messages(demos, version)
    states = [dict(msgs=base + [{"role": "user", "content": "Question: " + x["question"]}],
                   env={}, transcript=[], tokens=0, calls=0, calc_calls=0, calc_errors=0,
                   reminders=0, pred=None, done=False, stop_reason=None) for x in items]
    n_reminders = MAX_FORMAT_REMINDERS if version == "v2" else 0
    for step in range(MAX_CALC_CALLS + 1 + n_reminders):
        active = [s for s in states if not s["done"]]
        if not active:
            break
        outs = lm.generate([s["msgs"] for s in active], max_new_tokens=AGENT_MAX_NEW_TOKENS,
                           stop_strings=["RESULT:", "ERROR:"])
        for s, o in zip(active, outs):
            text, cnt = o[0]
            s["tokens"] += cnt
            s["calls"] += 1
            # drop anything the model wrote after its first CALC / ANSWER line
            text = re.split(r"\n?(?:RESULT:|ERROR:)", text)[0].strip()
            calc = CALC_RE.search(text)
            ans = ANS_RE.search(text)
            if calc and (not ans or calc.start() < ans.start()) and s["calc_calls"] < MAX_CALC_CALLS:
                text = text[:calc.end()]
                ok, obs = calculator(calc.group(1).strip().strip("`"), s["env"], hint=(version == "v2"))
                s["calc_calls"] += 1
                s["calc_errors"] += (not ok)
                s["msgs"] += [{"role": "assistant", "content": text}]
                note = "" if s["calc_calls"] < MAX_CALC_CALLS else \
                    "\nNo calculator calls left. Write the final line ANSWER: <number>."
                s["msgs"] += [{"role": "user", "content": obs + note}]
                s["transcript"] += [("model", text), ("tool", obs + note)]
            elif (not ans and s["calc_calls"] == 0 and s["reminders"] < n_reminders):
                # v2: prose answer without any tool call -> one format reminder
                s["reminders"] += 1
                s["msgs"] += [{"role": "assistant", "content": text},
                              {"role": "user", "content": FORMAT_REMINDER}]
                s["transcript"] += [("model", text), ("tool", FORMAT_REMINDER)]
            else:
                s["transcript"].append(("model", text))
                if ans:
                    s["pred"], s["stop_reason"] = to_number(ans.group(1)), "answer"
                else:                              # no tool call and no ANSWER line
                    s["pred"], s["stop_reason"] = extract_answer(text), "no_answer_line"
                s["done"] = True
    for s in states:
        if not s["done"]:                          # cannot happen with the forced final turn
            s["stop_reason"] = "limit"
            vals = list(s["env"].values())
            s["pred"] = float(vals[-1]) if vals else None
    return [dict(outputs=[f"[{r}] {t}" for r, t in s["transcript"]], pred=s["pred"], tokens=s["tokens"],
                 calls=s["calls"], calc_calls=s["calc_calls"], calc_errors=s["calc_errors"],
                 reminders=s["reminders"], stop_reason=s["stop_reason"]) for s in states]

# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def score(items, res):
    for x, r in zip(items, res):
        r["gold"] = gold_answer(x["answer"])
        r["correct"] = same(r["pred"], r["gold"])
        r["question"] = x["question"]
    n = len(res)
    return dict(accuracy=sum(r["correct"] for r in res) / n, correct=sum(r["correct"] for r in res), n=n,
                total_tokens=sum(r["tokens"] for r in res), model_calls=sum(r["calls"] for r in res))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--out", default="results")
    ap.add_argument("--methods", default="zero_shot,four_shot,self_consistency,reflection,calculator_agent",
                    help="comma-separated; calculator_agent_v2 = revised agent (see report)")
    args = ap.parse_args()

    train, test = load_gsm8k()
    demos = train[10:14]                       # training examples 11-14
    items = train[0:10] if args.split == "dev" else test[0:30]
    out_dir = os.path.join(args.out, args.split)
    os.makedirs(out_dir, exist_ok=True)

    lm = LM()
    summary = {}
    t0 = time.time()
    four = None
    methods = args.methods.split(",")
    for name in methods:
        t = time.time()
        if name == "zero_shot":
            res = run_zero_shot(lm, items, demos)
        elif name == "four_shot":
            res = four = run_four_shot(lm, items, demos)
        elif name == "self_consistency":
            res = run_self_consistency(lm, items, demos)
        elif name == "reflection":
            res = run_reflection(lm, items, demos, four if four is not None else run_four_shot(lm, items, demos))
        elif name == "calculator_agent":
            res = run_agent(lm, items, demos, "v1")
        elif name == "calculator_agent_v2":
            res = run_agent(lm, items, demos, "v2")
        else:
            raise ValueError(name)
        s = score(items, res)
        s["seconds"] = round(time.time() - t, 1)
        if name.startswith("calculator_agent"):
            s["format_reminders"] = sum(r["reminders"] for r in res)
            s["calculator_calls"] = sum(r["calc_calls"] for r in res)
            s["calculator_errors"] = sum(r["calc_errors"] for r in res)
            s["stop_reasons"] = dict(Counter(r["stop_reason"] for r in res))
        if name == "reflection":
            s["changed"] = sum(r["initial_pred"] != r["pred"] for r in res)
            s["wrong_to_right"] = sum((not same(r["initial_pred"], r["gold"])) and r["correct"] for r in res)
            s["right_to_wrong"] = sum(same(r["initial_pred"], r["gold"]) and not r["correct"] for r in res)
        summary[name] = s
        with open(os.path.join(out_dir, f"{name}.jsonl"), "w") as f:
            for i, r in enumerate(res):
                f.write(json.dumps(dict(idx=i + 1, **r), ensure_ascii=False) + "\n")
        print(f"{name:18s} acc={s['accuracy']:.3f} ({s['correct']}/{s['n']}) "
              f"tokens={s['total_tokens']} calls={s['model_calls']} [{s['seconds']}s]", flush=True)

    summary["_meta"] = dict(model=MODEL_ID, split=args.split, device=lm.dev, torch=torch.__version__,
                            gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                            seconds=round(time.time() - t0, 1), seed=SEED,
                            sc=dict(samples=SC_SAMPLES, temperature=SC_TEMPERATURE, top_p=SC_TOP_P))
    tag = "" if len(methods) > 1 else "_" + methods[0]
    with open(os.path.join(out_dir, f"summary{tag}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    lines = ["| Method | Accuracy | Total generated tokens | Model calls |", "|---|---|---|---|"]
    for k, v in summary.items():
        if not k.startswith("_"):
            lines.append(f"| {k} | {v['correct']}/{v['n']} ({100 * v['accuracy']:.1f}%) | {v['total_tokens']} | {v['model_calls']} |")
    open(os.path.join(out_dir, f"summary{tag}.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
