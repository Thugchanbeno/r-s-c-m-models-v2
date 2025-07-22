import json
import spacy
import re

try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print(
        "spaCy model 'en_core_web_sm' not found. "
        "Please run 'python -m spacy download en_core_web_sm'"
    )
    exit()

def create_bio_tagged_data_for_ner(description, all_skill_mentions_sorted_by_len):
    """
    Creates BIO-tagged data for a single description using spaCy for tokenization.

    Args:
        description (str): The project description text.
        all_skill_mentions_sorted_by_len (list): A list of all skill strings
            (canonical names and all their aliases), pre-sorted by length descending.

    Returns:
        list: A list of (token_text, bio_tag) tuples.
    """
    doc = nlp(description)
    tokens_info = []
    for token in doc:
        tokens_info.append({
            "text": token.text,
            "start_char": token.idx,
            "end_char": token.idx + len(token.text),
            "label": "O"  # Initialize all as 'O'
        })

    for skill_text in all_skill_mentions_sorted_by_len:
        pattern = r"(?<!\w)" + re.escape(skill_text) + r"(?!\w)"
        try:
            for match in re.finditer(pattern, description, re.IGNORECASE):
                match_start_char, match_end_char = match.span()
                
                first_token_in_current_match_tagged = False
                for i, token_data in enumerate(tokens_info):
                    if token_data["start_char"] < match_end_char and \
                       token_data["end_char"] > match_start_char:
                
                        if tokens_info[i]["label"] == "O":
                            if not first_token_in_current_match_tagged:
                                tokens_info[i]["label"] = "B-SKILL"
                                first_token_in_current_match_tagged = True
                            else:
                                tokens_info[i]["label"] = "I-SKILL"
        except re.error as e:
            print(f"Regex error for skill '{skill_text}' with pattern '{pattern}': {e}")
            continue
            
    return [(token["text"], token["label"]) for token in tokens_info]

# --- Load Canonical Skills and Aliases ---
try:
    with open("QhalaRSCM.skills.json", "r", encoding="utf-8") as f:
        canonical_skills_data = json.load(f)
except FileNotFoundError:
    print("Error: QhalaRSCM.skills.json not found. Please ensure the file path is correct.")
    exit()
except json.JSONDecodeError:
    print("Error: QhalaRSCM.skills.json contains invalid JSON.")
    exit()

all_skill_mentions = set()
for skill_item in canonical_skills_data:
    if skill_item.get("name"):
        all_skill_mentions.add(skill_item["name"])
    if isinstance(skill_item.get("aliases"), list):
        for alias in skill_item["aliases"]:
            if alias: 
                all_skill_mentions.add(alias)

sorted_all_skill_mentions = sorted(list(all_skill_mentions), key=len, reverse=True)

print(f"Loaded {len(sorted_all_skill_mentions)} unique skill mentions (including aliases) for tagging.")

try:
    with open("projects.json", "r", encoding="utf-8") as f:
        projects_data = json.load(f)
except FileNotFoundError:
    print("Error: projects.json not found. Please ensure the file path is correct.")
    exit()
except json.JSONDecodeError:
    print("Error: projects.json contains invalid JSON.")
    exit()


ner_training_output = []
for i, project in enumerate(projects_data):
    description = project.get("description")
    # project_required_skills = project.get("requiredSkills", []) # Canonical skills for this project

    if not description:
        print(f"Warning: Project '{project.get('name', 'Unnamed Project ' + str(i))}' has no description. Skipping.")
        continue
    
    # Pass the globally sorted list of all skill mentions (canonical + aliases)
    tagged_token_label_pairs = create_bio_tagged_data_for_ner(description, sorted_all_skill_mentions)
    ner_training_output.append(tagged_token_label_pairs)

# --- Save in CoNLL-like format ---
output_filename = "ner_training_corpus_v4.txt"
tokens_count = 0
projects_count = 0
with open(output_filename, "w", encoding="utf-8") as f_out:
    for project_tags in ner_training_output:
        if not project_tags: # Should not happen if description exists
            continue
        projects_count += 1
        for token_text, bio_label in project_tags:
            # Basic check to avoid writing empty tokens or lines if spaCy produces them
            if token_text and token_text.strip(): 
                f_out.write(f"{token_text} {bio_label}\n")
                tokens_count += 1
        f_out.write("\n") # Separator between projects/descriptions

print(f"Generated '{output_filename}' with {tokens_count} tokens from {projects_count} projects.")