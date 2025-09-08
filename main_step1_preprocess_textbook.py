import fitz #pip install pymupdf
import re

def extract_clean_text_with_formatting(pdf_path, start=0, end=71):
    doc = fitz.open(pdf_path)
    clean_text = ""

    print("--- Extracted Text and Formatting Info ---")

    for page_num in range(start, end):
        page = doc[page_num]
        blocks = page.get_text("dict")["blocks"]

        for block in blocks:
            if "lines" not in block:
                continue

            for line in block["lines"]:
                for span in line["spans"]:
                    text = span["text"].strip()
                    size = span["size"]
                    flags = span["flags"]
                    font = span.get("font", "")

                    print(f" Page {page_num+1} | Font: {font}  | Size: {size} | Flags: {flags} | Text: '{text}'")

                    if size > 23 and flags >= 20:
                        continue
                    clean_text += text + " "

    doc.close()
    return clean_text.strip()

#Page 1 | Font: Helvetica-Bold  | Size: 24.0 | Flags: 16 | Text: 'ANIMAL FARM'
#Page 1 | Font: Helvetica-Bold  | Size: 18.0 | Flags: 16 | Text: 'by George Orwell'
#Page 1 | Font: Times-Roman  | Size: 14.0 | Flags: 4 | Text: ''
#Page 1 | Font: Helvetica-Bold  | Size: 18.0 | Flags: 16 | Text: 'I'
#Page 1 | Font: Times-Roman  | Size: 14.0 | Flags: 4 | Text: 'MR. JONES, of the Manor Farm, had locked the hen-houses for the'
#Page 1 | Font: Times-Roman  | Size: 14.0 | Flags: 4 | Text: 'night, but was too drunk to remember to shut the popholes. With the


def extract_clean_text(pdf_path, start=1, end=71):
    doc = fitz.open(pdf_path)
    all_page_paragraphs = []

    for page_num in range(start - 1, end):
        page = doc[page_num]
        blocks = page.get_text("dict")["blocks"]

        page_paragraphs = []

        for block in blocks:
            if "lines" not in block:
                continue

            paragraph_text = ""
            for line in block["lines"]:
                line_text = ""
                for span in line["spans"]:
                    text = span["text"].strip()
                    size = span.get("size", 0)
                    flags = span.get("flags", 0)

                    if not (flags == 4 and 12 <= size <= 16):
                        continue

                    if text:
                        text = re.sub(r'\b(Mr|Mrs|Ms|Dr|Sir|Madam|Mx|Prof)\b(?!\.)', r'\1.', text)
                        line_text += text + " "

                line_text = line_text.strip()
                if line_text:
                    paragraph_text += line_text + " "

            paragraph_text = paragraph_text.strip()
            if paragraph_text:
                if paragraph_text.endswith(":"):
                    paragraph_text = paragraph_text[:-1] + "."

                paragraph_text = re.sub(r'\b(\w+)-(\w+)\b', r'\1 \2', paragraph_text)

                page_paragraphs.append(paragraph_text)

        all_page_paragraphs.append(page_paragraphs)

    doc.close()

    #Merge across pages
    merged_paragraphs = []
    for i, page_paragraphs in enumerate(all_page_paragraphs):
        if i == 0:
            merged_paragraphs.extend(page_paragraphs)
            continue

        if not merged_paragraphs:
            continue

        # Check last paragraph of previous page and first of this one
        prev_last = merged_paragraphs[-1]
        current_first = page_paragraphs[0] if page_paragraphs else ""

        if prev_last and current_first:
            if not prev_last.endswith((".", "!", "?")) and current_first[0]:
                # Merge them
                merged = prev_last + " " + current_first
                merged_paragraphs[-1] = merged
                page_paragraphs = page_paragraphs[1:]

        merged_paragraphs.extend(page_paragraphs)

    #Join paragraphs with double line breaks to preserve paragraph spacing
    cleaned_text = "\n\n".join(merged_paragraphs)

    #Replace em-dashes with commas (optional)
    cleaned_text = re.sub(r"\s*—\s*", ", ", cleaned_text)
    cleaned_text = re.sub(r"[ \t]+", " ", cleaned_text)

    return cleaned_text.strip()


#Example usage:
pdf_path = "animalfarm.pdf"

clean_text = extract_clean_text(pdf_path, start=1, end=71)

with open("preprocessed.txt", "w", encoding="utf-8") as f:
    f.write(clean_text)

print("\nPreprocessing PDF to text file completed. Wrote: preprocessed.txt\n")
