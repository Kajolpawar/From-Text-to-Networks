import re
from pathlib import Path
import spacy

# Your SVO extractor
from main_findsvo import findSVOs, filter_svos_no_pronouns, filter_svos_no_self_loops

nlp = spacy.load("en_core_web_sm")

RELCL_DEPS = {"relcl", "acl:relcl", "acl"}
ADVCL = "advcl"
WH_SET = {"which", "who", "whom", "that", "where", "when"}  #excluded what here

HONORIFIC_RE = r"^(Mr|Mrs|Ms|Dr|Sir|Madam|Mx|Prof)\.?$"

def span_text_from_head(head_tok):
    doc = head_tok.doc
    pieces = []

    if head_tok.i > 0 and re.match(HONORIFIC_RE, doc[head_tok.i - 1].text):
        pieces.append(doc[head_tok.i - 1].text)

    name_tokens = [head_tok]
    i = head_tok.i + 1
    while i < len(doc) and doc[i].pos_ == "PROPN" and doc[i].dep_ not in {"case", "det"}:
        name_tokens.append(doc[i])
        i += 1

    pieces.append(" ".join(t.text for t in name_tokens))
    return " ".join(pieces).strip()

def find_antecedent_for_relpron(t):
    """For which/who/whom/that used as relative pronouns (nsubj/dobj of a relcl)."""
    #climb from the pronoun's head up to a relcl/acl:relcl node
    cur = t.head
    while cur.dep_ not in RELCL_DEPS and cur.head != cur:
        cur = cur.head
    if cur.dep_ in RELCL_DEPS and cur.head.pos_ in {"NOUN", "PROPN"}:
        return cur.head
    return None

def find_antecedent_for_where_when(t):
    """For where/when as relative adverbs marking an advcl attached to a noun."""
    cur = t.head
    while cur.dep_ != ADVCL and cur.head != cur:
        cur = cur.head
    if cur.dep_ == ADVCL and cur.head.pos_ in {"NOUN", "PROPN"}:
        return cur.head
    return None

def build_antecedent_map(sent_doc):
    """Return dict mapping WH tokens- antecedent string for this sentence."""
    amap = {}
    for t in sent_doc:
        low = t.text.lower()
        if low not in WH_SET:
            continue

        # 'that' can be relative pronoun or complementizer 'mark'
        if low in {"which", "who", "whom", "that"} and (t.pos_ in {"PRON", "DET"}):
            ant = find_antecedent_for_relpron(t)
            if ant:
                amap[t.text] = span_text_from_head(ant)
                # mark 'that' specially to avoid clausal 'that'
                if low == "that":
                    amap["that@relcl"] = amap[t.text]

        elif low in {"where", "when"}:
            ant = find_antecedent_for_where_when(t)
            if ant:
                amap[t.text] = span_text_from_head(ant)

    return amap

def replace_wh_with_antecedent(arg_text, amap, sent_doc):
    """If arg_text is a bare WH token, replace with its antecedent; otherwise return as-is.
       Also avoid replacing complementizer 'that' by requiring antecedent in amap.
    """
    if not arg_text:
        return arg_text

    #Exact token match first
    if arg_text in amap:
        return amap[arg_text]

    low = arg_text.lower()
    #prefer relcl 'that' mapping if present
    if low == "that" and "that@relcl" in amap:
        return amap["that@relcl"]

    if low in {k.lower() for k in amap.keys()}:
        #find the original-cased key
        for k, v in amap.items():
            if k.lower() == low:
                return v

    return arg_text

def extract_svos_from_text(text, apply_filter):
    doc = nlp(text)

    #spacy's sentence iterator returns spans- enumerate- index for logging
    sentences = [s for s in doc.sents]

    output_lines = []
    all_svos = []

    for idx, sent_span in enumerate(sentences, start=1):
        sentence = sent_span.text.strip()
        sent_doc = nlp(sentence)  #fresh parse for svo

        #Build antecedent map for this sentence
        antecedent_map = build_antecedent_map(sent_doc)

        #Extract SVOs from your function
        svos, debug_messages, dep_tree = findSVOs(sent_doc)

        output_lines.append(f"\n--- Sentence {idx}: '{sentence}' ---")
        output_lines.append("Dependency Tree:")
        for dep in dep_tree:
            output_lines.append(f"  {dep}")
        output_lines.append("Debug Messages:")
        for msg in debug_messages:
            output_lines.append(f"  {msg}")

        #Post-process SVOs- replace WH subjects/objects with antecedents
        canon_svos = []
        if svos:
            for svo in svos:
                # accept tuples of length 3+; keep extras unchanged
                if isinstance(svo, (list, tuple)) and len(svo) >= 3:
                    s, v, o = svo[0], svo[1], svo[2]

                    s_c = replace_wh_with_antecedent(str(s), antecedent_map, sent_doc)
                    o_c = replace_wh_with_antecedent(str(o), antecedent_map, sent_doc)

                    #reassemble
                    if len(svo) == 3:
                        canon = (s_c, v, o_c)
                    else:
                        canon = (s_c, v, o_c, *svo[3:])
                    canon_svos.append(canon)
                else:
                    canon_svos.append(svo)

        if apply_filter:
            canon_svos = filter_svos_no_pronouns(sent_doc, canon_svos)
            canon_svos = filter_svos_no_self_loops(canon_svos)

        output_lines.append("SVOs:")
        if canon_svos:
            for svo in canon_svos:
                output_lines.append(f"  {svo}")
                all_svos.append(svo)
        else:
            output_lines.append("  []")

    output = "\n".join(output_lines)
    print(output)
    Path("output.txt").write_text(output, encoding="utf-8")
    Path("svo_list.txt").write_text("\n".join(map(str, all_svos)), encoding="utf-8")

if __name__ == "__main__":
    input_text = Path("coref_resolved_text.txt").read_text(encoding="utf-8")
    #extract_svos_from_text(input_text)
    extract_svos_from_text(input_text, apply_filter=True)