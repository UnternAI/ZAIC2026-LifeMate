import hashlib
import json
from pathlib import Path
from .quality_ledger import Q, QualityLedger, set_quality_md


if __name__=='__main__':
    r=build();print(json.dumps({'status':r['status'],'open':r['open']},sort_keys=True))
