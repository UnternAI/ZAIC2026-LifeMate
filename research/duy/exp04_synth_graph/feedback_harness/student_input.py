import json,os,sys
from pathlib import Path


if __name__=='__main__':print(json.dumps(build(json.load(sys.stdin)),ensure_ascii=False))
