from main_findsvo import findSVOs, nlp

'''
tok = nlp("The cat ate mouse.")
svos = findSVOs(tok)
print(svos)
'''

text = "All of the animals followed her. The red hot car raced the competition. Alice, Bob and Carol wrote a book.\
MR. JONES, of the Manor Farm, had locked the hen houses for the night, but was too drunk to remember to shut the popholes. With the ring of light from his lantern dancing from side to side, he lurched across the yard, kicked off his boots at the back door, drew himself a last glass of beer from the barrel in the scullery, and made his way up to bed, where Mrs. Jones was already snoring. \
Mr.Jones locked the hen houses for the night. No animals harmed humans. Animals did not harm humans. Animal didnt harm humans.Animal didn't harm humans.\
Animal never harm human. Animals harm no human. Animals harm humans. Animals doesnt harm human.\
Animals does'nt harm human.She is ill. She is a doctor. Is everyone here? Is it? That was a great movie. She has been waiting. " \
"She has been waiting for hours. She does a lot. He had a shower. The soup tastes delicious. I’m your friend. The sky looks blue. " \
"She bought apples and oranges. she helped sia, dia and him. She reads books. She writes and edits articles. " \
"John and Mary eat pizza. Alice, Bob and Carol wrote a book. She and Kate taught Sia and Dia. John and Kate read and write books and articles. " \
"The Cat eats mouse. the cats eat mouse. The cat ate mouse. The cat ate mice. The cat will eat Mouse. The cats ate mice. The cat eats mice." \
"The cat eats the mouse. John plays football. Mary gave John a gift. The mouse was eaten by the cat. A gift was given to John by Mary. She likes delicious food." \
"He is running fast. They have finished the work. I will call you. She can swim. she is beating him." \
"The plants grow tall. The farmer grows tomatoes. She plays smart." \
"There is a book on the table. There were many people in the room." \
"He does not like coffee. They didn’t finish the project." \
"I want to eat pizza. She said that she loves music. He promised to help me. " \
"She made a decision. " \
"WOW! " \
"All of the animals followed Giraffe." \
"One of the animals followed her." \
"Charlie runs a big factory. Charlie runs quickly. Charlie runs to the factory in the city. Charlie runs a factory that makes chocolate. Charlie runs three factories. " \
"This single farm of ours would support a dozen horses, twenty cows, hundreds of sheep and all of them living in a comfort and a dignity that are now almost beyond ours’s imagining." \


#text = "The Cat eats mouse. the cats eat mouse. The cat ate mouse. The cat ate mice. The cat will eat Mouse. The cats ate mice. The cat eats mice."
#plural-singular, lemmatised (tenses), captilised- normal svos- using inflect- DONE

#transitive verbs- sv-o, s-v- multiple o , passive voice, extended obj-with adjective
#text = "The cat eats the mouse. John plays football. Mary gave John a gift. The mouse was eaten by the cat. A gift was given to John by Mary. She likes delicious food."
#done- for passive it says skipping verb-no subj and obj- dubgging msg

#copular/linking verb
#text = "She is a doctor. They seem tired. The soup tastes delicious. She tastes food."

#auxillary/modal verbs
#text = "He is running fast. They have finished the work. I will call you. She can swim. she is beating him. "
#all fine except it,finish,work- replaces they with it because of the function normalize_entity

#existential construction
#text = "There is a book on the table. There were many people in the room."
#works

#clausal components
#text = "I want to eat pizza. She said that she loves music. He promised to help me."

#negation
#text = "He does not like coffee. They didn’t finish the project."
#fixed they now is they not it, and svo has negated verb
# so that it treats negated verb and verb as diff entities in my network grpah



#coordinated verbs/objects
#text = "The boy ate and drank. She bought apples and oranges. John and Mary visited Paris."
#converted propernoun paris to pari in the svo- other svs fine

#complex sentences
#text = "Although it was raining, they went outside. I know that he likes her."
#again i know her, he like her as svos- is wrong

#questions
#text = "Who ate the cake? Did John call Mary?"
#who treated as nsubj- who eat cake, john call mary as svo-?? doubt ask prof

#imperatives
#text = "Close the door. Please sit down."
#no svo- done


#text = "The cat eats mouse. Sia dances. She is happy. The mouse was eaten. Is it? Is everyone here? She is a doctor. That was a great movie. She has been waiitng for hours. She does a lot. He had a shower. The soup tastes delicious. I'm your friend. The sky looks blue."

# Normalize curly apostrophes BEFORE parsing
text = text.replace("’", "'").replace("‘", "'")

doc = nlp(text)

all_svos = []

for i, sent in enumerate(doc.sents, 1):
    print(f"\nSentence {i}: {sent.text}")
    svos, debug_messages, dep_tree = findSVOs(sent)
    print("SVOs:", svos)
    print("Debug Messages:", debug_messages)
    print("Dependency Tree:", dep_tree)
    all_svos.extend(svos)
