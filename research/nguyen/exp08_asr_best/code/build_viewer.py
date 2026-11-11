import json
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; OUT = HERE / 'out'


data = json.dumps({'public': load('public'), 'train': load('train'), 'meta': meta}, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')
tpl = (HERE / 'viewer_template.html').read_text(encoding='utf-8')

out.write_text(tpl.replace('/*__DATA__*/null', data), encoding='utf-8');
