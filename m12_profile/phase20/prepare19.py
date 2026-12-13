"""Same pinned Phase8 corpus recipe, plus independent devtest."""
import random,hashlib,json
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
from transformers import AutoTokenizer

def prepare(root,split):
    expected={"dev":997,"devtest":1012}[split]
    tok=AutoTokenizer.from_pretrained(str(root/"model"),local_files_only=True,trust_remote_code=False)
    langs={"en":("eng_Latn","英语"),"zh":("zho_Hans","简体中文"),"ja":("jpn_Jpan","日语"),"de":("deu_Latn","德语"),"fr":("fra_Latn","法语"),"es":("spa_Latn","西班牙语"),"ru":("rus_Cyrl","俄语"),"ar":("arb_Arab","阿拉伯语"),"ko":("kor_Hang","韩语"),"pt":("por_Latn","葡萄牙语"),"it":("ita_Latn","意大利语"),"vi":("vie_Latn","越南语"),"th":("tha_Thai","泰语")}
    available=set(pq.ParquetFile(root/("dataset/"+split+".parquet")).schema_arrow.names)
    assert all(c in available for c,_ in langs.values())
    df=pd.read_parquet(root/("dataset/"+split+".parquet"),columns=[c for c,_ in langs.values()])
    assert len(df)==expected and not df.isna().any().any()
    rows=[]
    for other in langs:
        if other=="en":continue
        for src,dst in [("en",other),(other,"en")]:
            rows.extend(dict(id=f"{split}:{src}-{dst}:{i}",src=src,dst=dst,source=str(x),reference=str(y)) for i,(x,y) in enumerate(zip(df[langs[src][0]],df[langs[dst][0]])))
    random.Random(42).shuffle(rows)
    for i in range(0,len(rows),1024):
        batch=rows[i:i+1024]
        messages=[[{"role":"user","content":f"将以下文本翻译成{langs[r['dst']][1]}，只输出译文，不要解释：\n\n{r['source']}"}] for r in batch]
        texts=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        for r,ids in zip(batch,tok(texts,add_special_tokens=False)["input_ids"]):
            r["prompt_ids"]=ids
            assert len(ids)+512<=2048
    assert len({r["id"] for r in rows})==len(rows)==expected*24
    primary=[r for r in rows if {r["src"],r["dst"]}=={"en","zh"}]
    warm={0:[],1:[]}
    for lang in ("en","zh"):
        for i,r in enumerate(sorted([r for r in primary if r["src"]==lang],key=lambda r:len(r["prompt_ids"]))):
            warm[(i+(lang=="zh"))%2].append(r)
    assert [len(warm[g]) for g in (0,1)]==[expected,expected]
    # Keep warmup / hot comparison and timed development tasks disjoint.
    sustained_rows=[r for r in rows if {r["src"],r["dst"]}!={"en","zh"}]
    assert len(sustained_rows)==expected*22
    return rows,warm,sustained_rows
