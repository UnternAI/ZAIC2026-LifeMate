import hashlib,json,math,random,time
from pathlib import Path

def read_rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


SEGMENTS='qwen35_native_xml_thinking_segments_v1'

def encode_segments(row,tokenizer,max_length=16384):

    ids,labels=[],[]
    for text,has_loss in row['segments']:
        part=tokenizer.encode(text,add_special_tokens=False)
        ids+=part;labels+=part if has_loss else [-100]*len(part)
    if len(ids)>max_length or not any(v!=-100 for v in labels):return None

    if tokenizer.encode(''.join(t for t,_ in row['segments']),add_special_tokens=False)!=ids:return None
    return {'input_ids':ids,'labels':labels,'attention_mask':[1]*len(ids)}

def sparse_loss(model,batch):

    import torch,torch.nn.functional as F
    labels=batch['labels'][0]
    positions=torch.nonzero(labels[1:]!=-100).squeeze(-1)
    assert positions.numel()>0
    inner=model.get_base_model() if hasattr(model,'get_base_model') else model
    extra={'position_ids':batch['position_ids']} if 'position_ids' in batch else {}
    hidden=inner.model(input_ids=batch['input_ids'],attention_mask=batch['attention_mask'],use_cache=False,**extra)[0]
    logits=inner.lm_head(hidden[0,positions]).float()
    return F.cross_entropy(logits,labels[positions+1])

def encode(row,tokenizer,max_length=16384):
    if row.get('format')==SEGMENTS:return encode_segments(row,tokenizer,max_length)
    if row.get('format')=='messages_reasoned_v1':


        prompt=tokenizer.apply_chat_template(row['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=True)
        assert prompt.endswith('<think>\n'),'Thinking template must open one reasoning block'
        source=row.get('reasoning_source','solver');assert source in ('solver','teacher','empty')
        reason=row['reasoning'].strip()
        if source=='empty':
            assert not reason,'empty-think row must not carry reasoning'
            target='\n</think>\n\n'+json.dumps(row['target'],ensure_ascii=False,separators=(',',':'))
        else:
            if not reason or len(tokenizer.encode(reason,add_special_tokens=False))>512:return None
            target=reason+'\n</think>\n\n'+json.dumps(row['target'],ensure_ascii=False,separators=(',',':'))
        prefix=tokenizer.encode(prompt,add_special_tokens=False);suffix=tokenizer.encode(target,add_special_tokens=False)
        eos=tokenizer.convert_tokens_to_ids('<|im_end|>')
        if len(prefix)+len(suffix)+1>max_length:return None
        return {'input_ids':prefix+suffix+[eos],'labels':[-100]*len(prefix)+suffix+[eos],'attention_mask':[1]*(len(prefix)+len(suffix)+1)}
    if row.get('format')=='reasoned_actions_v1':
        from .reasoned_data import encode as reasoned_encode
        return reasoned_encode(row,tokenizer,max_length)
    if row.get('format')=='verifier_gold_v1':
        from .verifier_data import encode as verifier_encode
        return verifier_encode(row,tokenizer,max_length)
    if row.get('format')=='native_tools_v1':
        from .native_data import encode as native_encode
        return native_encode(row,tokenizer,max_length)
    assert row.get('format') in [None,'causal_actions_v2'], 'Unknown training row format'
    text=tokenizer.apply_chat_template(format_messages(row),tokenize=False,add_generation_prompt=True,enable_thinking=False)
    prompt=tokenizer.encode(text,add_special_tokens=False)
    target=tokenizer.encode(json.dumps(row["target"],ensure_ascii=False,separators=(",",":")),add_special_tokens=False)
    eos=tokenizer.convert_tokens_to_ids("<|im_end|>")
    if eos is None:eos=tokenizer.eos_token_id
    ids=prompt+target+[eos]
    if len(ids)>max_length:return None
    return {"input_ids":ids,"labels":[-100]*len(prompt)+target+[eos],"attention_mask":[1]*len(ids)}


def suffix_loss(model,batch,supervised_tokens):

    import torch.nn.functional as F
    n=int(supervised_tokens)
    assert 0<n<batch['input_ids'].shape[1]
    inputs={k:v for k,v in batch.items() if k!='labels'}
    outputs=model(**inputs,use_cache=False,logits_to_keep=n+1)
    logits=outputs.logits[:,:-1,:].float()
    labels=batch['labels'][:,-n:]
    return F.cross_entropy(logits.reshape(-1,logits.shape[-1]),labels.reshape(-1))


def mask_padding_states(hidden_states,attention_mask):

    if attention_mask is not None and attention_mask.shape[1]>1:
        return (hidden_states*attention_mask[:,:,None]).to(hidden_states.dtype)
    return hidden_states
