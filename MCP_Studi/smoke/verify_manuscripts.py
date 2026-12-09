from pathlib import Path
import csv
import math
import re

from docx import Document
from PIL import Image, ImageDraw
from pypdf import PdfReader

out=Path("MCP_Studi")
stage=out/"smoke"
records=list(csv.DictReader((out/"evaluation_holdout.csv").open(encoding="utf-8", newline="")))
names={("full","fixed75"):"F75",("full","fixed100"):"F100",("full","fixed150"):"F150",("full","quantile6"):"Q6",("adaptive","fixed100"):"P+F100",("adaptive","quantile6"):"P+Q6"}
idx={(r["predictor"],float(r["alpha"]),names[r["scoring"],r["grouping"]]):r for r in records}
assert len(idx)==24, len(idx)


def check_numbers(expected, actual, title):
    assert len(actual)==len(expected), (title, actual, expected)
    for a,b in zip(actual,expected):
        assert math.isclose(float(a.replace(",",".")), float(b),abs_tol=.005001), (title,a,b)


for name, article in (("Draft_Manuskrip_MCP",False),("Manuskrip_MCP_Template_Jurnal",True)):
    d=Document(out/(name+".docx"))
    assert len(d.inline_shapes)==1
    assert d._element.xml.count("<m:oMath>")==5
    assert len(d.tables)==2
    data=d.tables[0] if article else d.tables[1]
    assert len(data.rows)-1==(12 if article else 24)
    for line in data.rows[1:]:
        row=[c.text.strip() for c in line.cells]
        if article:
            model="likelihood" if row[0]=="Likelihood" else "logrank"
            values=[100*float(idx[model,a,row[1]][x]) for a in [.01,.005] for x in ["fpr","tpr","f1"]]
            check_numbers(values,row[2:],name)
        else:
            model="likelihood" if row[0]=="Lik." else "logrank"
            a=float(row[1].replace(",","."))/100
            exp=idx[model,a,row[2]]
            values=[float(exp[k]) for k in ["tp","fp","tn","fn"]]+[100*float(exp[k]) for k in ["fpr","tpr","f1"]]+[float(exp[k]) for k in ["delta_fpr_pp","delta_tpr_pp"]]
            check_numbers(values,row[3:],name)
    if article:
        abst=next(p.text for p in d.paragraphs if p.style.name=="Abstract").removeprefix("ABSTRACT ")
        keyword=next(p.text for p in d.paragraphs if p.style.name=="IT").removeprefix("INDEX TERMS ").split(", ")
        n=len(re.findall(r"\b[\w.-]+(?:,[0-9]+)?\b",abst))
        assert 200<=n<=250 and len(keyword)==4 and keyword==sorted(keyword)
        print(f"{name}: abstract {n} words, four alphabetical index terms")
    pgs=PdfReader(stage/(name+".pdf")).pages
    extracted=[p.extract_text() for p in pgs]
    assert all(len(t)>300 for t in extracted), [len(t) for t in extracted]
    print(f"{name}: {len(pgs)} pages; {len(data.rows)-1} result rows verified against the holdout CSV")
    joined="\n".join(extracted)
    assert "FIGURE 1. FIGURE 1." not in joined and "Preparation of Papers" not in joined
    (stage/(name+".txt")).write_text("\n".join(f"===== PAGE {i+1} =====\n"+t for i,t in enumerate(extracted)),encoding="utf-8")
    pages=[stage/f"{name}-{i+1}.png" for i in range(len(pgs))]
    ncol=3 if len(pages)>4 else 2
    contact=Image.new("RGB",(ncol*465,((len(pages)+ncol-1)//ncol)*620),"#e0e4e9")
    labels=ImageDraw.Draw(contact)
    for i,page in enumerate(pages):
        preview=Image.open(page).convert("RGB")
        preview.thumbnail((449,596))
        x,y=(i%ncol)*465+7,(i//ncol)*620+3
        contact.paste(preview,(x,y+18))
        labels.text((x,y),f"Page {i+1}",fill="#242528")
    contact.save(stage/(name+"-contact.png"))

