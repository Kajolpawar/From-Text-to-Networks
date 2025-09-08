# Portions of this SVO extraction script were initially inspired by:
# https://github.com/umarprasanna/subject-verb-object-triplet-detection
# The original logic was adapted and significantly modified and enhanced for this project.


import spacy
from spacy.tokens import Token
import inflect


# Load spaCy model
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Error: 'en_core_web_md' model not found. Install it with: python -m spacy download en_core_web_md")
    exit(1)

SUBJECTS = {"nsubj"}
OBJECTS = {"dobj"} 

# Initialize spaCy and inflect
#nlp = spacy.load("en_core_web_sm")
inflect_engine = inflect.engine()

def normalize_entity(token):
    # Keep proper nouns capitalized
    if token.pos_ == "PROPN":
        return token.text  # Keep original capitalization
    
     # For common nouns, singularize but keep first letter lowercase
    elif token.pos_ == "NOUN":
        word = token.text.lower()
        singular = inflect_engine.singular_noun(word)
        if singular:
            return singular  
        else:
            return token.lemma_.lower()   # ensures fallback is singular

    # For pronouns (e.g., he, she), lowercase them
    elif token.pos_ == "PRON":
        return token.text.lower()

    # Fallback: use lemma (default lowercase)
    return token.lemma_

def normalize_verb(token):
    return token.lemma_.lower()


def _is_non_aux_verb(tok):
    return tok.pos_ == "VERB" and tok.dep_ not in {"aux", "auxpass"}

def _get_subs_from_conjunctions(subs, visited=None):
    if visited is None:
        visited = set()
    more_subs = []
    for sub in subs:
        if sub.i in visited:
            continue
        visited.add(sub.i)
        for conj in sub.conjuncts:
            if conj.i not in visited and conj.pos_ in {"NOUN", "PROPN", "PRON"} and conj.dep_ not in {"appos", "compound"}:
                more_subs.append(conj)
                more_subs.extend(_get_subs_from_conjunctions([conj], visited))
        for tok in sub.rights:
            if tok.dep_ in SUBJECTS or tok.pos_ in {"NOUN", "PROPN", "PRON"} and tok.dep_ not in {"appos", "compound"}:
                if tok.i not in visited:
                    more_subs.append(tok)
                    more_subs.extend(_get_subs_from_conjunctions([tok], visited))
    return more_subs

def _base_conj_source(tok):
    """Walk back through conj chain to the first non-conj token."""
    cur = tok
    while cur.dep_ == "conj" and cur.head != cur:
        cur = cur.head
    return cur


def _get_objs_from_conjunctions(objs, visited=None):
    if visited is None:
        visited = set()
    more_objs = []
    for obj in objs:
        if obj.i in visited:
            continue
        visited.add(obj.i)

        # 1) direct right-side conj siblings (your original idea)
        for tok in obj.rights:
            if tok.dep_ in {"dobj", "conj"} and tok.pos_ in {"NOUN", "PROPN", "PRON"}:
                if tok.i not in visited:
                    more_objs.append(tok)
                    more_objs.extend(_get_objs_from_conjunctions([tok], visited))

        # 2) also use spaCy's built-in conjuncts (covers nested “... and him”)
        for conj in obj.conjuncts:
            if conj.pos_ in {"NOUN", "PROPN", "PRON"} and conj.i not in visited:
                more_objs.append(conj)
                more_objs.extend(_get_objs_from_conjunctions([conj], visited))

    return more_objs


def _get_all_subs(v):
    subs = []

    #Primary subject detection
    for child in v.children:
        # skip appositives/compounds — they aren't subjects
        if child.dep_ in {"appos", "compound"}:
            continue

        if child.dep_ in SUBJECTS or (
            child.dep_ == "dobj"
            and child.pos_ in {"NOUN", "PROPN", "PRON", "NUM"}
            and any(grandchild.dep_ == "prep" for grandchild in child.children)
        ):
            head_noun = child

            #Head noun correction: look inside prep → pobj
            if child.pos_ in {"DET", "PRON", "NUM"}:
                for subchild in child.children:
                    if subchild.dep_ == "prep":
                        for pobj in subchild.children:
                            if pobj.dep_ == "pobj" and pobj.pos_ in {"NOUN", "PROPN"}:
                                head_noun = pobj
                                break
                        if head_noun != child:
                            break
            subs.append(head_noun)

    #Conjunction handling
    extended_subs = []
    for sub in subs:
        extended_subs.append(sub)
        extended_subs.extend([
            conj for conj in sub.conjuncts if conj.pos_ in {"NOUN", "PROPN", "PRON"}
        ])
    
    subs = extended_subs
    subs.extend(_get_subs_from_conjunctions(subs, visited=set()))
    
    return subs

def _canonicalize_of_phrase(head):
    """
    If the object head is a quantifier-like head with an 'of' preposition,
    return the pobj under 'of' (e.g., 'hundreds of sheep' -> 'sheep').
    This is generic: no hard-coded list, just looks for 'of' → pobj.
    """
    # Look for a 'of' preposition attached to the head
    for child in head.rights:
        if child.dep_ == "prep" and child.lemma_ == "of":
            # Prefer a nominal pobj
            for gc in child.children:
                if gc.dep_ == "pobj" and gc.pos_ in {"NOUN", "PROPN"}:
                    return gc
    return head


def _get_all_objs(v, visited_verbs=None):
    if visited_verbs is None:
        visited_verbs = set()
    objs = []
    subjects = {s.i for s in _get_all_subs(v)}  #Avoid overlap
    for child in v.children:  #Only direct children
        # Skip "that"/"which"/"who" etc. acting as relative pronouns or complementizers
        if child.lower_ in {"that", "which", "who", "whom", "whose"} and child.dep_ == "dobj":
            continue
        if child.dep_ in OBJECTS and child.pos_ in {"NOUN", "PROPN", "PRON"} and child.i not in subjects:
            objs.append(child)
        elif child.pos_ == "PRON" and child.i not in subjects and child.dep_ not in {"nsubj", "dep", "appos"}:
            objs.append(child)
    objs.extend(_get_objs_from_conjunctions(objs))
    # Normalize quantified heads (e.g., "hundreds of sheep" -> "sheep")
    objs = [_canonicalize_of_phrase(o) for o in objs]
    
    return objs


def is_negated(verb, subjects, objects):
    """
    Return True if the action described by `verb` should be considered negated,
    by scanning:
      - verb children (dep_ == 'neg' or negative adverb),
      - aux children (their children for 'neg'),
      - subject subtrees for negative determiners/words,
      - object subtrees for negative determiners/words.

    verb: spaCy Token (the verb)
    subjects: list of spaCy Tokens (subject heads)
    objects: list of spaCy Tokens (object heads)
    """

    NEG_WORDS = {
    "no", "none", "nobody", "nothing", "neither", "never", "nowhere",
    "not", "n't", "without"
    }

    # 1) Direct negation on the verb (child with dep_ == 'neg' or negative token)
    for child in verb.children:
        if child.dep_ == "neg" or child.lower_ in NEG_WORDS:
            return True
        # adverbial negation attached to verb (e.g., "never")
        if child.dep_ == "advmod" and child.lower_ in NEG_WORDS:
            return True

    # 2) Auxiliary-level negation: (e.g., "didn't", "has not been")
    for aux in (c for c in verb.children if c.dep_ == "aux"):
        for c in aux.children:
            if c.dep_ == "neg" or c.lower_ in NEG_WORDS:
                return True

    # Helper to scan subtree tokens for negative detectors
    def subtree_has_neg(token):
        for tok in token.subtree:
            # common negation words (covers determiners like 'No', quantifiers like 'none')
            if tok.lower_ in NEG_WORDS:
                return True
            # explicit negation dependency
            if tok.dep_ == "neg":
                return True
            # detect negative determiners explicitly (some parses tag 'no' as DET)
            if tok.dep_ == "det" and tok.lower_ in {"no", "none"}:
                return True
        return False

    # 3) Subject-level negation
    for sub in subjects:
        if subtree_has_neg(sub):
            return True

    # 4) Object-level negation
    for obj in objects:
        if subtree_has_neg(obj):
            return True

    return False



def to_str(tokens):
    return tokens.text

def _get_all_verbs(tokens):
    main_verbs = [tok for tok in tokens if _is_non_aux_verb(tok)]
    all_verbs = main_verbs.copy()
    visited_verbs = set([v.i for v in main_verbs])
    for v in main_verbs:
        conjs = [tok for tok in v.conjuncts if _is_non_aux_verb(tok) and tok.i not in visited_verbs]
        all_verbs.extend(conjs)
        visited_verbs.update([conj.i for conj in conjs])
    return all_verbs

def is_copular_verb(v):
    copular_verbs = {"be", "seem", "appear", "look", "taste", "feel", "become","remain", "grow", "turn", "stay", "get", "prove", "sound", "smell", "keep", "shine"}

    lemma_lower = v.lemma_.lower()
    text_lower = v.text.lower()

    #Check lemma or common contractions of 'be'
    if lemma_lower in copular_verbs or text_lower in {"'m", "'re", "'s", "am", "is", "are", "was", "were"}:
        #Check for typical copular complements or misparsed dobj
        for child in v.children:
            if child.dep_ in {"acomp", "attr"}:
                return True
        #If no complement, not copular
        return False

    return False

def is_reporting_verb(v):
    for child in v.children:
        if child.dep_ == "punct" and child.text in {'"', '“', '”'}:
            return True
    return False


def get_pos_in_sentence(text: str, sent_doc) -> str:
    """
    Return POS of a token in sent_doc matching `text` by:
      1) exact text match,
      2) OR lemma-insensitive match (so 'houses' matches 'house').
    Trailing punctuation in `text` is ignored.
    """
    t = text.strip().rstrip(".,;:!?").lower()
    if not t:
        return ""
    for tok in sent_doc:
        # strip punctuation on token surface for safety
        surf = tok.text.rstrip(".,;:!?").lower()
        if surf == t or tok.lemma_.lower() == t:
            return tok.pos_
    return ""

def filter_svos_no_pronouns(sent_doc, svos):
    """
    Keep only triples where subject and object are NOUN/PROPN by POS in THIS sentence,
    and drop self-loops (case-insensitive).
    No external lists and no extra parsing.
    """
    out = []
    for s, v, o in svos:
        if s.strip().lower() == o.strip().lower():
            continue
        s_pos = get_pos_in_sentence(str(s), sent_doc)
        o_pos = get_pos_in_sentence(str(o), sent_doc)
        if s_pos in {"NOUN", "PROPN"} and o_pos in {"NOUN", "PROPN"}:
            out.append((s, v, o))
    return out

def filter_svos_no_self_loops(svos):
    """
    Remove SVO triples where subject == object after normalization.
    """
    filtered = []
    for sub, verb, obj in svos:
        if sub != obj:  # keep only if subject and object differ
            filtered.append((sub, verb, obj))
    return filtered

def verb_has_any_object(v):
    """
    Return True if the verb `v` has either:
    - a direct object (dobj)
    - or a prepositional object (pobj through a prep)
    """
    for ch in v.children:
        if ch.dep_ == "dobj":
            return True
        if ch.dep_ == "prep":
            for gc in ch.children:
                if gc.dep_ == "pobj":
                    return True
    return False


def findSVOs(tokens):
    svos = []
    debug_messages = []
    dep_tree = []

    for tok in tokens:
        dep_tree.append(f"{tok.text} {tok.pos_} {tok.dep_}")

    all_verbs = _get_all_verbs(tokens) #has transtive verbs only

    if not all_verbs:
        # collect any tokens that are verbs or auxiliaries
        verbish = [tok for tok in tokens if tok.pos_ in {"VERB", "AUX"}]

        if not verbish:
            debug_messages.append("No verbs found in sentence (e.g., 'Wow!').")
            return svos, debug_messages, dep_tree

        # if we got here, there is at least one VERB/AUX
        has_cop = any(tok.dep_ == "cop" for tok in tokens)
        has_aux_only = all(tok.pos_ == "AUX" for tok in verbish)

        if has_cop:
            debug_messages.append("Copular verb construction (e.g., 'Plants grow tall ') — no direct object.")
        elif has_aux_only:
            debug_messages.append("Only auxiliary verbs found (e.g., 'Has he?') — skipping sentence.")
        return svos, debug_messages, dep_tree


    for v in all_verbs:
        # Skip passive constructions
        if any(child.dep_ == "auxpass" for child in v.children) or any(child.dep_ == "nsubjpass" for child in v.children):
            debug_messages.append(f"Skipping verb '{v.text}': passive voice detected.")
            continue
        if is_copular_verb(v) or is_reporting_verb(v):
            debug_messages.append(f"Skipping: Copular or reporting verb '{v.text}' — not transitive.")
            continue

        subs = _get_all_subs(v)
        objs = _get_all_objs(v)
        
        # Handle coordinated verbs without explicit subjects
        if not subs and v.dep_ in {"conj", "parataxis"} and v.head.pos_ == "VERB":
            inherited_subs = _get_all_subs(v.head)
            if inherited_subs:
                subs = inherited_subs
                debug_messages.append(
                    f"Inherited  subjects {[s.text for s in subs]} "
                    f"from head verb '{v.head.text}' for coordinated verb '{v.text}'."
                )
        
        # Handle coordinated verbs without explicit objects
        if v.dep_ in {"conj", "parataxis"} and v.head.pos_ == "VERB":
            child_objs = _get_all_objs(v)
            head_objs = _get_all_objs(v.head)

            # NEW CONDITION: propagate only if head has NO object
            if child_objs and not head_objs and not verb_has_any_object(v.head):
                debug_messages.append(
                    f"Propagating objects {[o.text for o in child_objs]} "
                    f"from '{v.text}' back to head verb '{v.head.text}'."
                )
                head_subs = _get_all_subs(v.head)
                for sub in head_subs:
                    for obj in child_objs:
                        if obj.pos_ in {"NOUN", "PROPN", "PRON"}:
                            svos.append((normalize_entity(sub),
                                        normalize_verb(v.head),
                                        normalize_entity(obj)))

        debug_messages.append(
            f"Processing verb '{v.text}' (dep: {v.dep_}, head: {v.head.text}): "
            f"found subjects {[s.text for s in subs]}, objects {[o.text for o in objs if o.pos_ in {'NOUN', 'PROPN', 'PRON'}]}"
        )

        if subs and objs:
            for sub in subs:
                for obj in objs:
                    if obj.pos_ in {"NOUN", "PROPN", "PRON"}:
                        normalized_sub = normalize_entity(sub)
                        normalized_obj = normalize_entity(obj)

                        #detect negation
                        negated = is_negated(v, subs, objs)
                        normalized_verb = normalize_verb(v)
                        if negated:
                            normalized_verb = "!" + normalized_verb

                        svos.append((normalized_sub, normalized_verb, normalized_obj))
        else:
            if not subs and not objs:
                debug_messages.append(f"Skipping verb '{v.text}': no subject and no object (not transitive).")
            elif not subs:
                debug_messages.append(f"Skipping verb '{v.text}': no subject found.")
            elif not objs:
                debug_messages.append(f"Skipping verb '{v.text}': no direct object found (may be intransitive or using prepositional object).")

    svos = list(set(svos))
    return svos, debug_messages, dep_tree
