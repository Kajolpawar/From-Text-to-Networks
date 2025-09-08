import re
from pathlib import Path
import spacy

#Load spaCy and en_coreference_web_trf (primary)
nlp = spacy.load("en_core_web_sm")
nlp_coref = spacy.load("en_coreference_web_trf")

#both pipelines share the transformer
nlp_coref.replace_listeners("transformer", "coref", ["model.tok2vec"])
nlp_coref.replace_listeners("transformer", "span_resolver", ["model.tok2vec"])
nlp.add_pipe("coref", source=nlp_coref)
nlp.add_pipe("span_resolver", source=nlp_coref)


HON_SET = {h.casefold() for h in ["Mr", "Mrs", "Ms", "Dr", "Sir", "Madam", "Mx", "Prof"]}

def _is_honorific(text: str) -> bool:
    return text.rstrip(".").casefold() in HON_SET

def fix_honorifics(text: str) -> str:
    #Normalize e.g. "Mr . Jones" -> "Mr. Jones"
    return re.sub(
        r'\b(?i:(mr|mrs|ms|dr|sir|madam|mx|prof))\s+\.',
        r'\1.',
        text,
        flags=re.IGNORECASE
    )

def normalize_proper_case(word: str) -> str:
    """Normalize ALLCAPS to Propercase, leave mixed case untouched."""
    if word.isupper() and len(word) > 1:
        return word.capitalize()
    return word

def extract_noun_chunk_with_honorifics(span):
    """Return canonical NP string for a mention span, expanding any honorific immediately to the left."""
    doc = span.doc
    root = span.root

    #If span already starts with an honorific, keep as-is
    if re.match(r'(?i)^(mr|mrs|ms|dr|sir|madam|mx|prof)\.?\s+[A-Z]', span.text):
        return span.text

    honorific_text = None
    if root.i >= 2 and doc[root.i - 1].text == "." and _is_honorific(doc[root.i - 2].text):
        honorific_text = normalize_proper_case(doc[root.i - 2].text.rstrip(".")) + "."
    elif root.i >= 1 and _is_honorific(doc[root.i - 1].text):
        honorific_text = normalize_proper_case(doc[root.i - 1].text.rstrip(".")) + "."

    #Build contiguous PROPN chain to the right
    name_tokens = [root]
    i = root.i + 1
    while i < len(doc):
        t = doc[i]
        if t.pos_ == "PROPN" and t.dep_ not in {"case", "det"}:
            name_tokens.append(t)
            i += 1
        else:
            break

    proper_name = " ".join(normalize_proper_case(t.text) for t in name_tokens)
    return f"{honorific_text} {proper_name}".strip() if honorific_text else proper_name


#Target pronoun logic

PERSONAL = {"i","you","he","she","it","we","they","me","him","her","us","them"}
DEMONSTRATIVE = {"this","that","these","those"}
REFLEXIVE = {"myself","yourself","himself","herself","itself","ourselves","themselves"}

TARGET_PRONOUNS = PERSONAL | DEMONSTRATIVE | REFLEXIVE

RELATIVE_PRONOUNS = {"who","whom","whose","which","that","where","when","what"}

def is_target_pronoun(token: spacy.tokens.Token) -> bool:
    """
    True only for personal/demonstrative/reflexive pronouns.
    Excludes possessive pronouns (PRP$) and relatives (who/which/that/…).
    """
    if token.pos_ != "PRON":
        return False
    low = token.lower_
    #exclude possessives and relative by tag and by list
    if token.tag_ == "PRP$":
        return False
    #exclude relatives
    if low in RELATIVE_PRONOUNS:
        return False
    return low in TARGET_PRONOUNS


#Coref resolver (only replacing target pronouns)

def resolve_corefs(text: str) -> str:
    """
    Use en_coreference_web_trf clusters to replace ONLY:
      - personal, demonstrative, reflexive pronouns (non-possessive)
    Leave possessives and relatives untouched.
    Keep your honorific-aware canonicalization.
    """
    doc = nlp(text)
    replacements = []
    taken = set()

    #iterate cluster groups
    for key in list(doc.spans.keys()):
        if not key.startswith("coref_clusters"):
            continue
        head_key = key.replace("coref_clusters", "coref_head_clusters")
        if head_key not in doc.spans:
            continue

        head_cluster = list(doc.spans[head_key])
        if not head_cluster:
            continue

        #canonical surface for the first head mention- allow repalcements of pronouns with only proper noun or noun
        canonical_head_mention = head_cluster[0]
        
        canonical_phrase = pick_nominal_canonical(head_cluster)
        if not canonical_phrase:
            continue  #skip this cluster entirely

        #traverse mentions in the head cluster (these are resolved heads)
        for mention in head_cluster:
            if mention == canonical_head_mention:
                continue

            #Only replace target pronouns
            root = mention.root
            if not is_target_pronoun(root):
                continue

            start, end = mention.start_char, mention.end_char
            #prevent overlapping replacements
            if any(p in taken for p in range(start, end)):
                continue

            replacements.append((start, end, canonical_phrase))
            taken.update(range(start, end))

    #Apply replacements from right to left
    resolved = text
    for start, end, repl in sorted(replacements, key=lambda x: x[0], reverse=True):
        resolved = resolved[:start] + repl + resolved[end:]
    return resolved

def first_head_is_target_pronoun(doc: spacy.tokens.Doc) -> bool:
    """
    If the FIRST head mention in any head cluster is a target pronoun, we allow prev paragraph as context.
    """
    for key in doc.spans.keys():
        if not key.startswith("coref_head_clusters_"):
            continue
        heads = doc.spans[key]
        if heads and is_target_pronoun(heads[0].root):
            return True
    return False

def span_root_is_nominal(span: spacy.tokens.Span) -> bool:
    """Return True if span.root is a nominal (NOUN or PROPN)."""
    return span.root.pos_ in {"NOUN", "PROPN"}

def pick_nominal_canonical(head_cluster):
    """
    From the cluster head spans, pick the first whose root is a noun/proper noun. If none exist, return None (skip replacement).
    """
    for sp in head_cluster:
        if span_root_is_nominal(sp):
            return extract_noun_chunk_with_honorifics(sp)
    return None

if __name__ == "__main__":
    #Read preprocessed text and normalize honorific spacing first
    raw_text = Path("preprocessed.txt").read_text(encoding="utf-8")
    raw_text = fix_honorifics(raw_text)

    #Prepare outputs/log files
    Path("coref_resolved_text.txt").write_text("", encoding="utf-8")
    Path("clusters_content.txt").write_text("", encoding="utf-8")
    Path("cluster_head.txt").write_text("", encoding="utf-8")

    #Split into paragraphs and resolve paragraph-wise with optional back-context
    paragraphs = [p.strip() for p in raw_text.split("\n\n") if p.strip()]
    out_paras = []

    for idx, para in enumerate(paragraphs, start=1):
        current_doc = nlp(para)

        #Dump clusters(for audit/debug)
        with open("clusters_content.txt", "a", encoding="utf-8") as f:
            for key in current_doc.spans.keys():
                if key.startswith("coref_clusters_"):
                    cnum = key.replace("coref_clusters_", "")
                    f.write(f"\n🔹 Paragraph {idx}: Cluster P{idx}_C{cnum}\n")
                    for i, span in enumerate(current_doc.spans[key], 1):
                        f.write(f"  {i}. {span.text}\n")

        with open("cluster_head.txt", "a", encoding="utf-8") as f:
            for key in current_doc.spans.keys():
                if key.startswith("coref_head_clusters_"):
                    cnum = key.replace("coref_head_clusters_", "")
                    f.write(f"\n🔹 Paragraph {idx}: Head Cluster P{idx}_C{cnum}\n")
                    for i, span in enumerate(current_doc.spans[key], 1):
                        f.write(f"  {i}. {span.text}\n")

        #Use previous paragraph as context only if first head mention is a target pronoun
        use_prev = first_head_is_target_pronoun(current_doc) and idx > 1
        context = (paragraphs[idx - 2] + "\n" + para) if use_prev else para

        resolved_context = resolve_corefs(context)

        #keep only this paragraph's resolved text (if we used back context)
        resolved_para = resolved_context.split("\n")[-1] if use_prev else resolved_context
        out_paras.append(resolved_para.strip())

    #Write the resolved text file
    Path("coref_resolved_text.txt").write_text("\n\n".join(out_paras) + "\n", encoding="utf-8")
    print("\nParagraph-wise coreference resolution complete (only personal/demonstrative/reflexive pronouns replaced). Wrote: coref_resolved_text.txt\n")
