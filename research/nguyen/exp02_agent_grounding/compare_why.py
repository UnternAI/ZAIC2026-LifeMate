import collections, json, sys

A_TAG, B_TAG = sys.argv[1], sys.argv[2]
N_SHOW = int(sys.argv[3]) if len(sys.argv) > 3 else 12


A, B = load(A_TAG), load(B_TAG)


def cm(X):
    return collections.Counter((x["gold_behaviour"], x["pred_behaviour"]) for x in X.values())


ca, cb = cm(A), cm(B)

lost = [i for i in A if B[i]["score"] < A[i]["score"]]
won = [i for i in A if B[i]["score"] > A[i]["score"]]


for g in sorted({grp(i) for i in A}):
    ids = [i for i in A if grp(i) == g]
    print(f"  {g:34s} n={len(ids):3d}  A={sum(A[i]['score'] for i in ids) / len(ids):5.1f}  B={sum(B[i]['score'] for i in ids) / len(ids):5.1f}")
for i in lost[:N_SHOW]:
    print(f"== {i} {A[i]['score']:.0f} -> {B[i]['score']:.0f} | {why(B[i])} | {B[i]['turns'][-1]['asr'][:110]}")
    print("   A:", json.dumps([(c["name"], c["arguments"]) for c in A[i]["pred_calls"] or []], ensure_ascii=False)[:230])
    print("   B:", json.dumps([(c["name"], c["arguments"]) for c in B[i]["pred_calls"] or []], ensure_ascii=False)[:230])
    print("   G:", json.dumps([(c["name"], c["arguments"]) for c in B[i]["gold_calls"]], ensure_ascii=False)[:230])
