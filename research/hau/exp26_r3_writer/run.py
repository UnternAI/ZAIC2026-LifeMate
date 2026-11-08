import json,pathlib,urllib.request,urllib.error,concurrent.futures,threading,time,collections,hashlib,zipfile,os
import argparse

P = SRC = None
rows = []
key = None

lock=threading.Lock()

def save(n,v):(P/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
