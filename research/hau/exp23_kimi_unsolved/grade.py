import argparse
import collections
import hashlib
import importlib.util
import json
import sys
import zipfile
from pathlib import Path
import run

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


leak_path=run.PACK15/'scripts/leak_gate.py'
L={'__file__':str(leak_path)}
exec(compile(leak_path.read_text().split('\nap = argparse.ArgumentParser',1)[0],str(leak_path),'exec'),L)


def original_grade(ref,req,response):
    reasoning,calls,content,rtok,err=C.parse(response)
    cls='no_response' if err=='no_response' else C.classify(ref,calls,{t['function']['name']:t['function'] for t in req['body']['tools']})
    reasons=[]
    if cls not in ('exact','fuzzy_ok'):reasons.append('action:'+cls)
    if err and err!='no_response':reasons.append(err)
    if not reasoning.strip():reasons.append('no_reasoning')
    if C.PROTOCOL.search(reasoning):reasons.append('protocol_words')
    if C.TOOL_MARKUP.search(content) and not calls:reasons.append('tool_call_as_text')
    if C.CJK.search(reasoning):reasons.append('cjk')
    visible=json.dumps(req['body']['messages'],ensure_ascii=False)+json.dumps(req['body']['tools'],ensure_ascii=False)
    if any(t not in visible for t in C.IDLIKE.findall(reasoning)):reasons.append('unseen_ids')
    n=rtok if rtok is not None else round(len(reasoning)/3.5)
    if n>4096:reasons.append('too_long')
    strict=not reasons
    relaxed,note=R.relaxed({'match_gold':strict,'action':calls,'reasoning':reasoning},ref)
    keep=strict or (cls=='optional_extra' and relaxed and not [x for x in reasons if not x.startswith('action:')])
    if keep and not strict:reasons=[x for x in reasons if x!='action:optional_extra']
    return {'class':cls,'kind':ref['kind'],'strict':strict,'keep':keep,'reasons':reasons,'think_tokens':n,'relaxed_note':note},reasoning,calls


if __name__=='__main__':main()
