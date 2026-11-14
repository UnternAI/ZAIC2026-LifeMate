import argparse
import hashlib
import json
import re
from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field
from .quality_ledger import Q, canonical


class LeakInput(BaseModel):
    model_config=ConfigDict(extra='forbid')
    before_text: str
    after_text: str
    protected_tokens: list[str]
    feedback_sentences: list[str]=Field(default_factory=list)
    vocabulary_complete: bool=False


def check(data):
    d=data if isinstance(data,LeakInput) else LeakInput.model_validate(data)
    if not d.vocabulary_complete:
        return {'verdict':'unknown','reason_codes':['gate_not_run'],'reason':'protected vocabulary incomplete'}
    def contains(text,token):
        return bool(re.search(r'(?<!\w)'+re.escape(token)+r'(?!\w)',text,re.IGNORECASE)) if token else False
    introduced=[token for token in d.protected_tokens if contains(d.after_text,token) and not contains(d.before_text,token)]
    copied=[x for x in d.feedback_sentences if x.strip() and x.casefold() in d.after_text.casefold() and x.casefold() not in d.before_text.casefold()]
    return {'verdict':'fail' if introduced or copied else 'pass','reason_codes':['repair_leak'] if introduced or copied else [],'introduced_protected_count':len(introduced),'copied_feedback_count':len(copied),'before_sha256':hashlib.sha256(d.before_text.encode()).hexdigest(),'after_sha256':hashlib.sha256(d.after_text.encode()).hexdigest(),'input_sha256':hashlib.sha256(canonical(d.model_dump())).hexdigest(),'checker_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    if not a.out.resolve().is_relative_to(Q.resolve()):p.error('output must live under the quality ledger root')
    result=check(json.loads(a.input.read_text()));result['evidence_refs']=[str(a.input)]
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in {'evidence_refs'}},sort_keys=True))


if __name__=='__main__':main()
