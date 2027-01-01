"""Narration for the practical cut, nineteen scenes.

Every number is read from results_final.json or pattern.json. The arc: the practical answer,
the corpus, the pattern one measure at a time (within events), the pooling twist, the measure
we will not advise on, what the pattern is worth, the decomposition, inside the event, the
leakage, three actions, the ceiling, the close.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "results_final.json")))
P = json.load(open(os.path.join(HERE, "pattern.json")))
ROW = {r["key"]: r for r in P["rows"]}

ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def spell(n):
    n = int(round(n))
    if n < 20:
        return ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        return TENS[t] + ("-" + ONES[o] if o else "")
    if n < 1000:
        h, r = divmod(n, 100)
        return ONES[h] + " hundred" + (" and " + spell(r) if r else "")
    if n < 1_000_000:
        th, r = divmod(n, 1000)
        if not r:
            return spell(th) + " thousand"
        return spell(th) + " thousand" + (" and " if r < 100 else " ") + spell(r)
    return f"{n:,}"


def Word(n):
    w = spell(n)
    return w[0].upper() + w[1:]


def dec(x, places=3):
    s = f"{x:.{places}f}"
    a, _, b = s.partition(".")
    lead = "zero" if a == "0" else spell(int(a))
    return lead + " point " + " ".join(ONES[int(c)] for c in b)


def pct(x, places=1):
    s = f"{x * 100:.{places}f}"
    a, _, b = s.partition(".")
    out = spell(int(a))
    if b and int(b):
        out += " point " + " ".join(ONES[int(c)] for c in b)
    return out + " percent"


def Pct(x, places=1):
    s = pct(x, places)
    return s[0].upper() + s[1:]


M = R["model"]
L = R["leakage"]
MN = P["model_named"]


def med(k):
    r = ROW[k]
    return spell(r["w"]), spell(r["l"])


def share(k, who):
    return pct(ROW[k][who])


def odds(k):
    return dec(ROW[k]["or"], 2)


def ev(k):
    return pct(ROW[k]["events"], 0)


TEXTS = {
    "open": """Winners show more evidence of the work: a repository, pictures of it running, the
data they used. But the biggest lever is not the page at all. It is the event you enter.""",

    "corpus": f"""{Word(R['n'])} hackathon submissions. {Word(R['n_events'])} events, from
{R['corpus']['years'][0]} to {R['corpus']['years'][-1]}. {Pct(R['rate'])} of them won. Every
entry comes from a published, openly licensed corpus, relabelled by us for whether it won. We
asked what the winners did differently.""",

    "ladder": f"""Eight measures separate winners from losers inside their own events:
{spell(P['n'])} submissions, across {spell(P['n_events'])} events, each winner compared with the
entries it was actually up against. Here they are one at a time, in order of size.""",

    "tags": f"""Technology tags. Winners have {med('num_tech_tags')[0]} at the median, the rest
{med('num_tech_tags')[1]}. In {ev('num_tech_tags')} of events the winner had more, and the
standardised difference, {dec(ROW['num_tech_tags']['d'], 2)}, is the largest in the pattern.""",

    "story": f"""Story length. Winners write {spell(ROW['story_len']['w'])} characters at the
median, the rest {spell(ROW['story_len']['l'])}. In {ev('story_len')} of events the winner wrote
more. Longer, not better: this data cannot tell those apart.""",

    "team": f"""Team size. Winners are {med('team_size')[0]} people at the median, the rest
{med('team_size')[1]}, and in {ev('team_size')} of events the winner's team was the larger one.
This is not a thing you can put on a page. It is a thing about who is on the other side.""",

    "video": f"""Now one that looks like nothing. A demo video: {share('video', 'w')} of winners
have one, {share('video', 'l')} of the rest. Almost identical. But compare entries inside the
same event and the odds ratio is {odds('video')}, holding in {ev('video')} of events. Odds
ratios do not pool. On the pooled shares alone you would throw this away.""",

    "images": f"""Gallery images. Winners post {med('n_img')[0]} at the median, the rest
{med('n_img')[1]}, and in {ev('n_img')} of events the winner had more. Show the thing working,
more than once.""",

    "repo": f"""A repository link. {Pct(ROW['repo_link']['w'])} of winners, {pct(ROW['repo_link']['l'])}
of the rest. Odds {odds('repo_link')}, holding in {ev('repo_link')} of events. It is the plainest
thing on this list to do, and one of the largest.""",

    "quant": f"""A quantitative claim. {Pct(ROW['quant_claim']['w'])} of winners,
{pct(ROW['quant_claim']['l'])} of the rest. Odds {odds('quant_claim')}, in {ev('quant_claim')} of
events. Modest, and real: saying what you measured helps, a little.""",

    "live": f"""A live link. {Pct(ROW['live_link']['w'])} of winners,
{pct(ROW['live_link']['l'])} of the rest. Odds {odds('live_link')}, in {ev('live_link')} of
events. The smallest gap in the pattern, and it is still there.""",

    "model": f"""And one we will not advise on. {Pct(MN['w'])} of winners name a model, against
{pct(MN['l'])} of the rest, which looks like a penalty. Inside events the odds ratio is
{dec(MN['within_or'], 2)}, pointing the other way. The two disagree, so this one is unstable, and
we are not going to tell you to hide your model.""",

    "worth": f"""That is the pattern. Now what it is worth. On the page alone, a model reaches an
AUC of {dec(M['page_gbm']['auc'])}. Add the event and it rises to
{dec(M['page_event_gbm']['auc'])}. Chance is zero point five. That is a large jump for metadata
that says nothing about the work.""",

    "leak": f"""And then the trap, which is why you can trust the rest.
{Word(L['n_features'])} columns in this corpus are derived from the outcome itself: whether an
entry was a finalist, what it placed, how many prizes the event gave. Feed those in and the
model reaches {dec(L['auc'], 2)}. It is not predicting anything. It is reading the answer. We
excluded all {spell(L['n_features'])} and report the honest number instead.""",

    "actions": f"""So, three things you can do tomorrow. Link a repository:
{pct(ROW['repo_link']['w'])} of winners do, {pct(ROW['repo_link']['l'])} of the rest. Put two
images on the page, not one. And write the longer version: {spell(ROW['story_len']['w'])}
characters, against {spell(ROW['story_len']['l'])}. None of these is a guarantee. They are the
levers the data actually shows.""",

    "ceiling": """The ceiling. The event is the bigger lever, so this is how to compete inside an
event, not how to guarantee anything. Two entries with identical pages can land differently
because one event handed out ten prizes and the other handed out two. And this is observational:
the label is ours, and the corpus is one published collection.""",

    "close": f"""So: link your code, show two pictures of it working, write it down properly, and
know that the room you are in matters more than the page you send. That is what
{spell(R['n'])} submissions say.""",
}

NAMES = ["open", "corpus", "ladder", "tags", "story", "team", "video", "images", "repo",
         "quant", "live", "model", "worth", "decomp", "inside", "leak", "actions", "ceiling",
         "close"]


def clean(t):
    return " ".join(t.split())


def main():
    import textwrap
    total = 0
    for i, name in enumerate(NAMES, 1):
        if name in ("decomp", "inside"):
            body = "(existing clip, unchanged)"
        else:
            body = clean(TEXTS[name])
        words = len(body.split())
        secs = words / 140 * 60
        total += secs
        print(f"\n=== scene {i:02d} {name}  ({words} words, ~{secs:.0f}s) ===")
        print(textwrap.fill(body, 96))
    print(f"\ntotal ~{total:.0f}s ({total / 60:.1f} min at 140 wpm)")


if __name__ == "__main__":
    main()
