import argparse,hashlib,json
from pathlib import Path

P=Path(__file__).resolve().parents[1]


FORMAT='messages_reasoned_mix_v1'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


if __name__=='__main__':main()
