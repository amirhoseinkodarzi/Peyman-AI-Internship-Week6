from __future__ import annotations
import argparse, json, random
from pathlib import Path
import numpy as np
import sentencepiece as spm
from datasets import load_dataset

TEMPLATE = "### دستور:\n{instruction}\n\n### ورودی:\n{input}\n\n### پاسخ:\n{output}\n"

def choose(row, names, default=""):
    for name in names:
        value = row.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return default

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--tokenizer", default="data/tokenizer.model")
    p.add_argument("--output-dir", default="data/coding")
    p.add_argument("--max-records", type=int, default=12000)
    p.add_argument("--seed", type=int, default=1406)
    args=p.parse_args()
    rng=random.Random(args.seed)
    ds=load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
    rows=[]
    for row in ds:
        instruction=choose(row,["instruction","question","prompt"])
        inp=choose(row,["input","context"])
        output=choose(row,["output","answer","response","completion"])
        if instruction and output and len(output)<8000:
            rows.append(TEMPLATE.format(instruction=instruction,input=inp or "ندارد",output=output))
    rng.shuffle(rows); rows=rows[:args.max_records]
    cut=max(1,int(len(rows)*0.95)); splits={"train":rows[:cut],"val":rows[cut:]}
    sp=spm.SentencePieceProcessor(model_file=args.tokenizer)
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    meta={"source":"iamtarun/python_code_instructions_18k_alpaca","seed":args.seed,"records":len(rows)}
    for name,texts in splits.items():
        ids=[]
        for text in texts:
            ids.extend(sp.encode(text, out_type=int)); ids.append(sp.eos_id())
        np.asarray(ids,dtype=np.uint16).tofile(out/f"{name}.bin")
        meta[f"{name}_records"]=len(texts); meta[f"{name}_tokens"]=len(ids)
    (out/"metadata.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(meta,ensure_ascii=False,indent=2))
if __name__=="__main__": main()
