"""
ats_utils.py — ResumeScreener AI Core Engine
Handles text extraction, NL job description parsing, keyword matching,
semantic scoring, language detection, and candidate ranking.
"""

import re
import os
import random
import numpy as np
import pdfplumber
from docx import Document
from PIL import Image
import pytesseract
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine

pytesseract.pytesseract.tesseract_cmd = r'C:\Users\alang\Desktop\tessaract\tesseract.exe'

# ── Sentence-transformer lazy loader ────────────────────────────────────────
_MODEL = None

# Best → fastest fallback order
# all-mpnet-base-v2            : best English quality (768-dim, ~420MB)
# paraphrase-multilingual-mpnet: best multilingual, handles Hindi/Arabic resumes
# all-MiniLM-L12-v2            : good quality, faster (384-dim, ~120MB)
# all-MiniLM-L6-v2             : fastest fallback (384-dim, ~90MB)
_PREFERRED_MODELS = [
    'all-mpnet-base-v2',
    'paraphrase-multilingual-mpnet-base-v2',
    'all-MiniLM-L12-v2',
    'all-MiniLM-L6-v2',
]
_LOADED_MODEL_NAME = None

def _get_model():
    """
    Load best available sentence-transformer model.
    Tries in quality order — uses whichever is already downloaded.
    To get the best results install the top model:
      pip install sentence-transformers
      python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-mpnet-base-v2')"
    """
    global _MODEL, _LOADED_MODEL_NAME
    if _MODEL is not None:
        return _MODEL
    for name in _PREFERRED_MODELS:
        try:
            from sentence_transformers import SentenceTransformer
            m = SentenceTransformer(name)
            _MODEL = m
            _LOADED_MODEL_NAME = name
            dim = m.get_sentence_embedding_dimension()
            print(f"[ATS] Semantic model: {name} ({dim}-dim)")
            return _MODEL
        except Exception:
            continue
    print("[ATS] No semantic model available — install: pip install sentence-transformers")
    _MODEL = "unavailable"
    return _MODEL


# ── FILE EXTRACTION ──────────────────────────────────────────────────────────

def extract_text_from_pdf(pdf_path):
    """
    Extract text from PDF using pdfplumber.
    pdfplumber correctly handles multi-column layouts and preserves reading order,
    unlike PyPDF2 which extracts columns separately (causing wrong line order).
    """
    text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    text += t + "\n"
    except Exception as e:
        print(f"[ATS] pdfplumber read error {pdf_path}: {e}")
        # Fallback: try pdfminer if pdfplumber fails
        try:
            from pdfminer.high_level import extract_text as pdfminer_extract
            text = pdfminer_extract(pdf_path) or ""
        except Exception as e2:
            print(f"[ATS] pdfminer fallback also failed: {e2}")
    return text


def extract_text_from_docx(docx_path):
    try:
        doc = Document(docx_path)
        return "\n".join(p.text for p in doc.paragraphs)
    except Exception as e:
        print(f"[ATS] DOCX read error {docx_path}: {e}")
        return ""


def extract_text_from_image(image_path):
    try:
        image = Image.open(image_path)
        return pytesseract.image_to_string(image)
    except Exception as e:
        print(f"[ATS] Image OCR error {image_path}: {e}")
        return ""


def parse_resume(filepath):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    if os.path.getsize(filepath) == 0:
        raise ValueError(f"File is empty: {filepath}")

    _, ext = os.path.splitext(filepath.lower())
    if ext == '.pdf':
        text = extract_text_from_pdf(filepath)
    elif ext in ['.docx', '.doc']:
        text = extract_text_from_docx(filepath)
    elif ext in ['.png', '.jpg', '.jpeg']:
        text = extract_text_from_image(filepath)
    else:
        raise ValueError(f"Unsupported format: {ext}")

    if not text or not text.strip():
        raise ValueError(f"No text extracted from: {filepath}")
    return text


# ── TEXT PREPROCESSING ───────────────────────────────────────────────────────

def preprocess_text(text):
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s\+\#]', ' ', text)
    return ' '.join(text.split())


# ──────────────────────────────────────────────────────────────────────────────
# PROGRAMMING LANGUAGE DETECTION
# Detects programming languages and technical skills mentioned in a resume.
# Used when JD says things like "knows various programming languages" or
# "has technical knowledge".
# ──────────────────────────────────────────────────────────────────────────────

KNOWN_LANGUAGES = [
    # Programming languages
    'python', 'java', 'javascript', 'typescript', 'c', 'c++', 'c#', 'php',
    'ruby', 'swift', 'kotlin', 'scala', 'go', 'golang', 'rust', 'r',
    'matlab', 'perl', 'bash', 'shell', 'powershell', 'dart', 'lua',
    'haskell', 'erlang', 'elixir', 'clojure', 'groovy', 'fortran', 'cobol',
    # Web/Frontend
    'html', 'css', 'react', 'angular', 'vue', 'jquery', 'bootstrap',
    'sass', 'less', 'webpack', 'next.js', 'gatsby', 'svelte',
    # Backend/Frameworks
    'node', 'node.js', 'express', 'django', 'flask', 'fastapi', 'spring',
    'laravel', 'rails', 'asp.net', 'fastapi', 'graphql', 'rest', 'soap',
    # Databases
    'sql', 'mysql', 'postgresql', 'sqlite', 'mongodb', 'redis', 'cassandra',
    'oracle', 'firebase', 'dynamodb', 'elasticsearch', 'mariadb',
    # Cloud/DevOps
    'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'jenkins', 'git',
    'github', 'gitlab', 'terraform', 'ansible', 'linux', 'ubuntu', 'devops',
    # Data/AI/ML
    'tensorflow', 'pytorch', 'keras', 'pandas', 'numpy', 'scikit-learn',
    'sklearn', 'matplotlib', 'seaborn', 'opencv', 'nlp', 'machine learning',
    'deep learning', 'data science', 'data analysis', 'power bi', 'tableau',
    # Design/Other
    'figma', 'canva', 'photoshop', 'illustrator', 'xd',
    'excel', 'word', 'powerpoint', 'jira', 'confluence', 'agile', 'scrum',
]

def detect_languages_in_resume(resume_text):
    """Detect all programming languages and tech skills present in resume."""
    resume_lower = resume_text.lower()
    found = []
    for lang in KNOWN_LANGUAGES:
        # Use word boundary matching for single-word langs, direct for phrases
        pattern = r'\b' + re.escape(lang) + r'\b'
        if re.search(pattern, resume_lower):
            found.append(lang)
    return found


# ──────────────────────────────────────────────────────────────────────────────
# NAME EXTRACTION
# Multi-pass approach with comprehensive blacklist
# ──────────────────────────────────────────────────────────────────────────────

# ──────────────────────────────────────────────────────────────────────────────
# CONTACT EXTRACTION — Name, Email, Phone
# ──────────────────────────────────────────────────────────────────────────────
#
# HOW NAME EXTRACTION WORKS (two-tier):
#
# TIER 1 — spaCy NER (if installed):
#   Uses a trained Named Entity Recognition model to identify PERSON entities.
#   Works on ANY resume format, language, or layout.
#   Install once with:
#       pip install spacy
#       python -m spacy download en_core_web_sm
#   Then restart Flask. The system auto-detects it.
#
# TIER 2 — Rule-based fallback (no install needed):
#   When spaCy is unavailable, uses a 5-strategy system:
#   1. ALL-CAPS name anywhere in document  (ALAN JOSE, ADARSH V NAIR)
#   2. Proximity to email — name is almost always near the email address
#   3. Resume header heuristic — name at top of document
#   4. Bold/large text heuristic — first substantial proper-noun line
#   5. Exhaustive scored scan — scores every line, picks highest confidence
# ──────────────────────────────────────────────────────────────────────────────

# ── spaCy lazy loader ────────────────────────────────────────────────────────
_NLP_MODEL = None
_NLP_AVAILABLE = None  # None = not yet tried, True/False = result

def _get_nlp():
    global _NLP_MODEL, _NLP_AVAILABLE
    if _NLP_AVAILABLE is not None:
        return _NLP_MODEL
    try:
        import spacy
        _NLP_MODEL = spacy.load("en_core_web_sm")
        _NLP_AVAILABLE = True
        print("[ATS] spaCy NER model loaded — using AI name extraction")
    except Exception:
        _NLP_MODEL = None
        _NLP_AVAILABLE = False
        print("[ATS] spaCy not available — using rule-based name extraction")
    return _NLP_MODEL


# ── Comprehensive blacklist — words that CANNOT be part of a person name ─────
_NAME_BLACKLIST = {
    # Section headers
    'resume','curriculum','vitae','cv','profile','summary','objective',
    'contact','references','declaration','page','skills','technical',
    'technologies','tools','platforms','languages','programming','frameworks',
    'databases','software','hardware','known','language','communication',
    'interpersonal','education','qualifications','certifications','courses',
    'training','workshops','bachelor','master','degree','university','college',
    'institute','school','department','faculty','course','certificate',
    'certified','percentage','cgpa','gpa','marks','score','grade',
    'experience','work','employment','projects','achievements','internship',
    'hobbies','interests','activities','awards','personal','details',
    'address','email','phone','mobile','linkedin','github','portfolio',
    'date','birth','dob','nationality','gender','name','marital','status',
    'career','about','section','other','information','hereby','place',
    'above','correct','true','best','knowledge','belief',
    # Soft skills — these appear as Title Case 2-word lines and fool naive extractors
    'critical','thinking','creative','communication','teamwork','leadership',
    'problem','solving','quick','learner','work','ethic','time','management',
    'decision','making','multitasking','adaptability','flexibility',
    'observation','hardworking','initiative','motivated','detail','oriented',
    'innovative','analytical','collaborative','organised','organized',
    'proactive','dedicated','passionate','responsible','punctual',
    # Job titles / roles
    'developer','engineer','designer','manager','analyst','consultant',
    'specialist','intern','fresher','graduate','professional','senior',
    'junior','lead','head','chief','director','officer','coordinator',
    'undergraduate','postgraduate','architect','researcher','scientist',
    'technician','administrator','executive','associate','assistant',
    'full','stack','front','end','back','web','mobile','data','cloud',
    'software','systems','product','project','business','marketing',
    # Tech terms
    'java','python','html','css','sql','javascript','typescript','php',
    'ruby','swift','kotlin','scala','golang','rust','matlab','react',
    'node','angular','vue','django','flask','spring','aws','azure','gcp',
    'docker','kubernetes','linux','windows','macos','mysql','postgresql',
    'mongodb','oracle','firebase','tensorflow','pytorch','keras','pandas',
    'numpy','git','github','bitbucket','jira','confluence','agile',
    'scrum','devops','testing','debugging','excel','word','powerpoint',
    'canva','figma','photoshop','illustrator','vscode','code','visual',
    # Common non-name words appearing in resume lines
    'secondary','higher','primary','holy','cross','government','public',
    'national','international','smart','crop','advisory','sign','detection',
    'placement','management','system','internship','pacelab','teklearn',
    'nptel','openweaver','letsupgrade','college','school','board',
    'company','pvt','ltd','inc','corp','technologies','solutions','services',
    'institute','foundation','trust','society','association',
    # Layout / design words seen in PDFs
    'layout','design','graphic','print','media','digital','branding',
    'illustration','typography','prototype','wireframe','mockup',
}

# Section-header words that DEFINITELY mean the line is not a name
_SECTION_HEADERS = {
    'skills','objective','education','experience','projects','certifications',
    'languages','internship','achievements','references','declaration',
    'summary','profile','contact','hobbies','interests','activities',
    'publications','awards','strengths','soft','technical','hard','about',
}


# ── EMAIL & PHONE EXTRACTION ──────────────────────────────────────────────────

def _extract_email(text):
    """Extract first email found anywhere in document."""
    m = re.search(r'[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}', text)
    return m.group(0).strip() if m else 'Not found'


def _extract_phone(text):
    """Extract phone number — handles Indian and international formats."""
    patterns = [
        r'\b(\+91[\s\-]?)?[6-9]\d{9}\b',          # Indian mobile
        r'\b\+\d{1,3}[\s\-]?\d{6,14}\b',          # International +XX XXXXXX
        r'\b\d{3}[\s\-]\d{3}[\s\-]\d{4}\b',     # US 123-456-7890
        r'\(\d{3}\)[\s]*\d{3}[\s\-]\d{4}',       # (123) 456-7890
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            digits = re.sub(r'\D', '', m.group(0))
            if 7 <= len(digits) <= 15:
                return m.group(0).strip()
    return 'Not found'


# ── NAME EXTRACTION ───────────────────────────────────────────────────────────

def _spacy_extract_name(text):
    """
    Use spaCy NER to find PERSON entities.
    Returns the most likely name or None.
    """
    nlp = _get_nlp()
    if not nlp:
        return None
    try:
        # Process first 1500 chars (name is almost always in header)
        doc = nlp(text[:1500])
        persons = [ent.text.strip() for ent in doc.ents if ent.label_ == "PERSON"]
        if persons:
            # Prefer shortest person entity in first occurrence (full names, not descriptions)
            # Filter: must be 2-4 words, no digits
            valid = []
            for p in persons:
                words = p.split()
                if (2 <= len(words) <= 4 and
                    not re.search(r'\d', p) and
                    not any(w.lower() in _NAME_BLACKLIST for w in words)):
                    valid.append(p)
            if valid:
                return valid[0]
    except Exception as e:
        print(f"[ATS] spaCy NER error: {e}")
    return None


def _rule_extract_name(lines, full_text):
    """
    Robust name extraction — works for any resume layout.
    
    Since we now use pdfplumber (correct reading order), the name is
    almost always in the first 5 lines. Strategy order:
    1. First 5 lines — fast path for standard/pdfplumber-extracted resumes  
    2. ALL-CAPS name anywhere in document — for any remaining edge cases
    3. Near email/phone — proximity-based fallback
    4. Best-scored line in entire document — last resort
    """

    # Phrases that look like names but are definitely NOT names
    _FAKE_PHRASES = {
        'vs code', 'visual studio', 'full stack', 'web design', 'layout design',
        'graphic design', 'ui design', 'ux design', 'software engineer',
        'data science', 'machine learning', 'deep learning', 'critical thinking',
        'creative thinking', 'quick learner', 'work ethic', 'soft skills',
        'hard skills', 'technical skills', 'problem solving', 'decision making',
        'time management', 'smart crop', 'sign language', 'computer science',
        'information technology', 'version control', 'holy cross',
        'higher secondary', 'secondary education', 'batch processing',
        'about me', 'objective', 'career objective',
    }

    def _cw(w):
        return re.sub(r'[^a-z]', '', w.lower())

    def _ok_word(w):
        """Word is acceptable as part of a person name."""
        if not re.match(r'^[A-Za-z][A-Za-z\-\.\']*$', w):
            return False
        c = _cw(w)
        if c in _NAME_BLACKLIST:
            return False
        if len(c) == 1:
            return w.isupper()   # single letter OK only as uppercase initial: V, K
        return True

    def _to_title(name):
        return ' '.join(w.capitalize() for w in name.split())

    def _score_line(line):
        """
        Score line as potential name candidate.
        Returns 0 if not a name, positive score otherwise.
        """
        line = line.strip()
        if not line or len(line) > 50:
            return 0
        # No digits, emails, special chars
        if re.search(r'[\d@/|\\=+\[\]{}#%$_&]', line):
            return 0
        words = line.split()
        if not (2 <= len(words) <= 4):
            return 0
        if not all(_ok_word(w) for w in words):
            return 0
        if any(_cw(w) in _NAME_BLACKLIST for w in words):
            return 0
        if any(_cw(w) in _SECTION_HEADERS for w in words):
            return 0
        if line.lower() in _FAKE_PHRASES:
            return 0

        score = 0
        long_words = [w for w in words if len(w) > 1]

        # ALL-CAPS (ADARSH V NAIR, ALAN JOSE) — strongest signal
        if len(long_words) >= 2 and all(w.isupper() for w in long_words):
            score = 120
        # Title Case (Alan George Joshy) — strong signal
        elif all(w[0].isupper() for w in words):
            score = 70
        elif words[0][0].isupper():
            score = 20
        else:
            return 0

        if len(words) == 3: score += 15
        elif len(words) == 2: score += 10

        # Penalise words that clearly aren't part of a human name
        penalty = {
            'design','designer','developer','engineer','manager','analyst',
            'consultant','intern','graduate','smart','crop','advisory',
            'sign','detection','placement','layout','graphic','web',
            'mobile','data','cloud','full','stack','front','back',
            'senior','junior','lead','head','chief','director','science',
            'secondary','higher','primary','holy','cross','government',
            'national','college','school','mangalam','kottayam','kerala',
        }
        if any(_cw(w) in penalty for w in words):
            score -= 90
        return max(score, 0)

    def _clean_name(name):
        """Drop trailing single-char artifacts (K from Kottayam etc.)."""
        words = name.split()
        while len(words) > 2 and len(words[-1]) == 1:
            words = words[:-1]
        return _to_title(' '.join(words))

    # ── STRATEGY 1: First 5 lines (pdfplumber puts name here) ────────────
    # With correct PDF reading order (pdfplumber), name is almost always
    # in the very first line. Check first 5 lines with high confidence.
    for line in lines[:5]:
        s = _score_line(line)
        if s >= 60:   # high-confidence match only
            return _clean_name(line.strip())

    # ── STRATEGY 2: ALL-CAPS anywhere in document ─────────────────────────
    # Fallback for any PDF where name isn't in first 5 lines
    for line in lines:
        line = line.strip()
        words = line.split()
        if not (2 <= len(words) <= 4):
            continue
        long_words = [w for w in words if len(w) > 1]
        if len(long_words) < 2:
            continue
        if not all(w.isupper() for w in long_words):
            continue
        if not all(_ok_word(w) for w in words):
            continue
        if any(_cw(w) in _NAME_BLACKLIST for w in words):
            continue
        if any(_cw(w) in _SECTION_HEADERS for w in words):
            continue
        if line.lower() in _FAKE_PHRASES:
            continue
        return _clean_name(line)

    # ── STRATEGY 3: Near email/phone (±5 lines) ──────────────────────────
    ref_idx = -1
    for i, line in enumerate(lines):
        if re.search(r'@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}', line):
            ref_idx = i
            break
    if ref_idx < 0:
        for i, line in enumerate(lines):
            if re.search(r'\b[6-9]\d{9}\b|\+\d{1,3}[\s\-]?\d{6,14}', line):
                ref_idx = i
                break

    if ref_idx >= 0:
        window = range(max(0, ref_idx - 6), min(len(lines), ref_idx + 7))
        best_s, best_n = 0, None
        for i in window:
            s = _score_line(lines[i])
            if s > best_s:
                best_s, best_n = s, lines[i].strip()
        if best_n and best_s >= 20:
            return _clean_name(best_n)

    # ── STRATEGY 4: Best-scored line in entire document ───────────────────
    best_s, best_n = 0, None
    for line in lines:
        s = _score_line(line)
        if s > best_s:
            best_s, best_n = s, line.strip()
    if best_n and best_s >= 60:
        return _clean_name(best_n)

    return 'Not found'



# ── MAIN CONTACT EXTRACTION FUNCTION ─────────────────────────────────────────

def extract_contacts_from_resume(text):
    """
    Extract name, email, and phone from resume text.

    Uses spaCy NER (if installed) for name extraction — works on ANY resume.
    Falls back to a 5-strategy rule-based system if spaCy is unavailable.

    Returns dict: {'name': str, 'email': str, 'phone': str}
    """
    lines = [l.strip() for l in text.split('\n') if l.strip()]

    result = {
        'name':  'Not found',
        'email': _extract_email(text),
        'phone': _extract_phone(text),
    }

    # Try spaCy first (most accurate)
    spacy_name = _spacy_extract_name(text)
    if spacy_name:
        result['name'] = spacy_name
        return result

    # Fallback to rule-based
    result['name'] = _rule_extract_name(lines, text)
    return result


def extract_name_from_resume(text):
    """Backward-compatible wrapper."""
    return extract_contacts_from_resume(text)['name']


# ──────────────────────────────────────────────────────────────────────────────
# NATURAL LANGUAGE JD PARSING
# Understands sentences like:
#   "I need a person skilled in python or canva"
#   "Looking for someone who knows various languages and has technical knowledge"
#   "Choose a candidate who has knowledge of programming languages"
# ──────────────────────────────────────────────────────────────────────────────

_STOP = {
    # ── Articles / prepositions / conjunctions ──────────────────────────────
    'i','a','an','the','and','or','with','in','for','to','of','at','by','on',
    'up','but','if','so','yet','nor','too','not','no','from','into','through',
    'during','before','after','above','below','between','each','few','most',
    'same','own','than','then','as','like','such','including','both','either',
    'neither','about','also','well','plus','more','very','just','even',

    # ── Pronouns ─────────────────────────────────────────────────────────────
    'who','what','which','that','this','these','those','he','she','it','its',
    'they','them','their','we','our','us','you','your','him','her','me','my',
    'his','i','one','someone','anyone','everyone',

    # ── Auxiliary / common verbs (NOT skills) ────────────────────────────────
    'is','are','be','was','were','been','being','have','has','had','will',
    'would','should','must','can','could','may','might','do','does','did',
    'get','got','need','needs','needed','want','wants','find','seek',
    'looking','seeking','apply','join','hire','hiring','require','required',
    'requires','requiring',

    # ── KEY FIX: English action-verbs used to describe the person ────────────
    # These appear in natural-language JDs but are NOT skills to search for
    'knows','know','knowing',
    'understand','understands','understood','understanding',
    'worked','works','work',
    'writes','write','written','wrote',
    'builds','build','built',
    'creates','create','created','creating',
    'develops','develop','developed','developing',
    'designs','design','designed','designing',
    'manages','manage','managed','managing',
    'leads','lead','led','leading',
    'uses','use','used','using',
    'handles','handle','handled','handling',
    'implements','implement','implemented','implementing',
    'deploys','deploy','deployed','deploying',
    'solves','solve','solved','solving',
    'prefers','prefer','preferred','preferring',

    # ── Descriptive adjectives / adverbs (NOT skills) ────────────────────────
    'good','great','strong','excellent','expert','experienced','senior',
    'junior','mid','proficient','familiar','comfortable','solid','deep',
    'broad','basic','advanced','intermediate','nice','ideal','ideally',
    'highly','ability','familiarity','background','clean','efficient',
    'scalable','robust','modern','latest','passionate','motivated',

    # ── Nouns about the role/person (NOT tech skills) ────────────────────────
    'person','candidate','individual','engineer','developer','programmer',
    'designer','analyst','specialist','professional','team','company',
    'organization','startup','job','role','position','opening','opportunity',
    'knowledge','skills','skill','experience','expertise','minimum','years',
    'year','months','month','least','various','multiple','especially',
    'particularly','specifically','responsibilities','requirements',

    # ── Generic programming words (too vague, not specific skills) ───────────
    'code','coding','codebase','program','programming','software','application',
    'system','platform','service','solution','tool','language','languages',
    'framework','library','package','module','algorithm','structure','pattern',
    'concept','principle','development','implementation','deployment',
    'project','product','feature','component','server','client','interface',
    'integration','automation',
    # Generic data/database words (keep specific: mysql, postgresql, mongodb, redis)
    'database','databases','datastore','storage','repository','data',

    # ── HR / resume boilerplate ──────────────────────────────────────────────
    'page','section','date','address','objective','summary','profile','cv',
    'resume','choose','select','pick','technical',
    'hire','hiring','other','any','all','some','many',
    'one','two','three','four','five','six','seven','eight','nine','ten',
    'first','second','third','fourth',
}

# Trigger phrases that imply "detect languages from the resume"
_LANGUAGE_TRIGGER_PHRASES = [
    r'various\s+languages', r'programming\s+languages', r'multiple\s+languages',
    r'different\s+languages', r'languages\s+known', r'technical\s+knowledge',
    r'technical\s+skills', r'coding\s+languages', r'knows\s+languages',
    r'language\s+skills', r'language\s+knowledge', r'tech\s+skills',
    r'has\s+languages', r'any\s+language', r'all\s+languages',
]

_TECH_SINGLE = {'c', 'r'}  # Known single-char tech names

# ──────────────────────────────────────────────────────────────────────────────
# ABBREVIATION / SHORTFORM EXPANSION TABLE
# Maps abbreviation → list of full forms (all lowercase).
# Also used in reverse: full form in JD → checks abbreviation in resume.
#
# HOW IT WORKS:
#   JD has "ML"      → also searches for "machine learning" in resume ✓
#   JD has "NLP"     → also searches for "natural language processing" ✓
#   JD has "OOP"     → also searches for "object oriented programming" ✓
#   JD has "REST"    → also searches for "restful api" / "rest api" ✓
#   (and vice versa for full forms in JD, abbreviations in resume)
# ──────────────────────────────────────────────────────────────────────────────

ABBR_MAP = {
    # ── AI / Machine Learning ──
    'ml':    ['machine learning', 'ml'],
    'ai':    ['artificial intelligence', 'ai'],
    'dl':    ['deep learning', 'dl'],
    'nlp':   ['natural language processing', 'nlp', 'natural language'],
    'cv':    ['computer vision', 'cv', 'image processing'],
    'rl':    ['reinforcement learning', 'rl'],
    'llm':   ['large language model', 'llm', 'language model'],
    'gen ai':['generative ai', 'gen ai', 'generative artificial intelligence'],
    'genai': ['generative ai', 'genai'],

    # ── Data Science / Analytics ──
    'ds':    ['data science', 'data scientist', 'ds'],
    'da':    ['data analysis', 'data analytics', 'data analyst', 'da'],
    'de':    ['data engineering', 'data engineer'],
    'etl':   ['extract transform load', 'etl', 'data pipeline'],
    'eda':   ['exploratory data analysis', 'eda'],
    'bi':    ['business intelligence', 'bi', 'power bi'],
    'kpi':   ['key performance indicator', 'kpi', 'performance metrics'],

    # ── Web / Frontend ──
    'js':    ['javascript', 'js'],
    'ts':    ['typescript', 'ts'],
    'html':  ['html', 'hypertext markup language'],
    'css':   ['css', 'cascading style sheets'],
    'dom':   ['document object model', 'dom'],
    'spa':   ['single page application', 'spa'],
    'pwa':   ['progressive web app', 'pwa'],
    'ux':    ['user experience', 'ux', 'ui ux', 'ux design'],
    'ui':    ['user interface', 'ui', 'ui design', 'ui ux'],
    'fe':    ['frontend', 'front end', 'front-end'],
    'be':    ['backend', 'back end', 'back-end'],
    'fs':    ['full stack', 'fullstack', 'full-stack'],

    # ── APIs / Architecture ──
    'api':   ['api', 'application programming interface', 'rest api', 'restful api'],
    'rest':  ['rest', 'restful', 'rest api', 'restful api'],
    'soap':  ['soap', 'simple object access protocol'],
    'grpc':  ['grpc', 'google remote procedure call'],
    'mvc':   ['mvc', 'model view controller', 'model-view-controller'],
    'mvvm':  ['mvvm', 'model view viewmodel'],
    'oop':   ['oop', 'object oriented programming', 'object-oriented', 'object oriented'],
    'oops':  ['oop', 'oops', 'object oriented programming', 'object-oriented'],
    'fp':    ['functional programming', 'fp'],
    'tdd':   ['test driven development', 'tdd'],
    'bdd':   ['behavior driven development', 'bdd'],
    'solid': ['solid principles', 'solid'],
    'dsa':   ['data structures', 'algorithms', 'data structures and algorithms', 'dsa'],

    # ── Cloud / DevOps ──
    'aws':   ['aws', 'amazon web services'],
    'gcp':   ['gcp', 'google cloud platform', 'google cloud'],
    'azure': ['azure', 'microsoft azure'],
    'ci':    ['continuous integration', 'ci'],
    'cd':    ['continuous deployment', 'continuous delivery', 'cd'],
    'cicd':  ['ci/cd', 'cicd', 'continuous integration', 'continuous deployment', 'devops pipeline'],
    'iac':   ['infrastructure as code', 'iac', 'terraform', 'ansible'],
    'k8s':   ['kubernetes', 'k8s'],
    'eks':   ['eks', 'elastic kubernetes service'],
    'ecs':   ['ecs', 'elastic container service'],

    # ── Databases ──
    'db':    ['database', 'db', 'dbms'],
    'dbms':  ['database management system', 'dbms'],
    'rdbms': ['relational database', 'rdbms', 'sql database'],
    'nosql': ['nosql', 'no sql', 'non relational database', 'mongodb', 'cassandra'],
    'orm':   ['orm', 'object relational mapping', 'sqlalchemy', 'hibernate'],

    # ── Security ──
    'cyber': ['cybersecurity', 'cyber security', 'information security'],
    'infosec':['information security', 'infosec', 'cybersecurity'],
    'soc':   ['security operations center', 'soc'],
    'iam':   ['identity and access management', 'iam'],
    'sso':   ['single sign on', 'sso'],
    'jwt':   ['json web token', 'jwt', 'token authentication'],
    'oauth': ['oauth', 'open authorization', 'oauth2'],
    'ssl':   ['ssl', 'tls', 'ssl tls', 'https'],
    'tls':   ['tls', 'ssl', 'ssl tls'],

    # ── Project / Methodology ──
    'pm':    ['project management', 'project manager', 'pm'],
    'ba':    ['business analysis', 'business analyst', 'ba'],
    'qa':    ['quality assurance', 'qa', 'testing', 'quality control'],
    'qc':    ['quality control', 'qc', 'quality assurance'],
    'sdlc':  ['software development life cycle', 'sdlc'],
    'agile': ['agile', 'agile methodology', 'scrum', 'kanban'],
    'erp':   ['enterprise resource planning', 'erp', 'sap'],
    'crm':   ['customer relationship management', 'crm', 'salesforce'],

    # ── Languages shorthand ──
    'py':    ['python', 'py'],
    'rb':    ['ruby', 'rb'],
    'kt':    ['kotlin', 'kt'],
    'ts':    ['typescript', 'ts'],
    'go':    ['golang', 'go'],

    # ── OS / Systems ──
    'os':    ['operating system', 'os', 'linux', 'windows'],
    'vm':    ['virtual machine', 'vm', 'virtualization'],
    'vcs':   ['version control', 'vcs', 'git', 'svn'],

    # ── Networking ──
    'tcp':   ['tcp', 'tcp/ip', 'networking'],
    'http':  ['http', 'https', 'web protocol'],
    'dns':   ['dns', 'domain name system'],
    'vpn':   ['vpn', 'virtual private network'],

    # ── Mobile ──
    'ios':   ['ios', 'iphone', 'apple mobile', 'swift', 'xcode'],
    'android':['android', 'kotlin', 'java android'],
    'rn':    ['react native', 'rn'],

    # ── Data Formats ──
    'json':  ['json', 'javascript object notation'],
    'xml':   ['xml', 'extensible markup language'],
    'csv':   ['csv', 'comma separated values'],
    'yaml':  ['yaml', 'yml'],

    # ── Tools ──
    'ide':   ['ide', 'integrated development environment', 'vscode', 'pycharm'],
    'vscode':['visual studio code', 'vscode', 'vs code'],
    'git':   ['git', 'version control', 'github', 'gitlab'],

    # ── Education / Certifications ──
    'mba':   ['master of business administration', 'mba'],
    'btech': ['bachelor of technology', 'b.tech', 'btech', 'be'],
    'mtech': ['master of technology', 'm.tech', 'mtech', 'me'],
    'bsc':   ['bachelor of science', 'b.sc', 'bsc'],
    'msc':   ['master of science', 'm.sc', 'msc'],
    'phd':   ['phd', 'doctorate', 'doctor of philosophy'],
}

# Build reverse map: full form → abbreviations that could appear in resume
# e.g. "machine learning" → ["ml"]
_FULL_TO_ABBR = {}
for abbr, fullforms in ABBR_MAP.items():
    for full in fullforms:
        if full != abbr:  # don't map abbr to itself
            if full not in _FULL_TO_ABBR:
                _FULL_TO_ABBR[full] = []
            _FULL_TO_ABBR[full].append(abbr)


def expand_abbreviation(term):
    """
    Given a term from the JD, return all equivalent search terms.
    'ML' → ['ml', 'machine learning']
    'machine learning' → ['machine learning', 'ml']
    """
    term_lower = term.lower().strip()
    equivalents = {term_lower}

    # Check if term IS an abbreviation
    if term_lower in ABBR_MAP:
        for full in ABBR_MAP[term_lower]:
            equivalents.add(full)

    # Check if term IS a full form (map to its abbreviations)
    if term_lower in _FULL_TO_ABBR:
        for abbr in _FULL_TO_ABBR[term_lower]:
            equivalents.add(abbr)

    # Also check multi-word: "machine learning" might be in ABBR_MAP values
    for abbr, fullforms in ABBR_MAP.items():
        if term_lower in fullforms:
            equivalents.add(abbr)
            for f in fullforms:
                equivalents.add(f)
            break

    return list(equivalents)


def _detect_language_trigger(job_description):
    """Return True if the JD contains phrases asking for general language knowledge."""
    jd_lower = job_description.lower()
    for pattern in _LANGUAGE_TRIGGER_PHRASES:
        if re.search(pattern, jd_lower):
            return True
    return False


def extract_keywords_from_jd(job_description):
    """
    Extract ONLY real skill/technology keywords from a job description.
    Handles:
    - Natural language: "i need a person who knows both python and c"
      → extracts only ['python', 'c']  (not 'knows', 'both', 'person')
    - Multi-word tech phrases: "machine learning", "deep learning", "node js"
      → merged into single keyword before stop-word filtering
    - Abbreviations: 'dl', 'ml', 'nlp' → kept as-is (expanded during matching)
    - Structured bullet-point JDs → works the same way

    Returns (keywords_list, language_trigger: bool)
    """
    language_trigger = _detect_language_trigger(job_description)

    text = job_description.lower()
    # Preserve special tech names
    text = text.replace('c++', 'cplusplus').replace('c#', 'csharp') \
               .replace('.net', 'dotnet').replace('node.js', 'nodejs') \
               .replace('vue.js', 'vuejs').replace('react.js', 'reactjs') \
               .replace('next.js', 'nextjs').replace('nuxt.js', 'nuxtjs')

    # Remove punctuation (keep alphanumeric + space)
    text = re.sub(r'[^\w\s]', ' ', text)
    tokens = re.split(r'[\s,;:\n\r]+', text)
    tokens = [t.strip() for t in tokens if t.strip()]

    # ── Step 1: Merge consecutive tokens into known multi-word phrases ────
    # Build a set of known multi-word tech phrases for fast lookup
    # (pulled from ABBR_MAP values + common compound tech names)
    KNOWN_PHRASES = set()
    for abbr, fullforms in ABBR_MAP.items():
        for f in fullforms:
            if ' ' in f:
                KNOWN_PHRASES.add(f)
    # Extra multi-word names that should survive token merging
    KNOWN_PHRASES.update({
        'machine learning', 'deep learning', 'natural language processing',
        'computer vision', 'reinforcement learning', 'data science',
        'data analysis', 'data analytics', 'data engineering',
        'artificial intelligence', 'generative ai',
        'large language model', 'node js', 'nodejs',
        'react native', 'full stack', 'front end', 'back end',
        'version control', 'object oriented', 'object oriented programming',
        'restful api', 'rest api', 'web development', 'software development',
        'application development', 'mobile development', 'cloud computing',
        'cyber security', 'information security', 'business intelligence',
        'data structures', 'software engineering', 'computer science',
        'neural network', 'neural networks', 'random forest', 'decision tree',
        'support vector', 'linear regression', 'logistic regression',
        'power bi', 'google cloud', 'amazon web services', 'microsoft azure',
        'ci cd', 'continuous integration', 'continuous deployment',
    })

    merged = []
    i = 0
    while i < len(tokens):
        # Try to match a 3-word phrase first, then 2-word
        matched_phrase = None
        for length in (3, 2):
            if i + length <= len(tokens):
                candidate = ' '.join(tokens[i:i+length])
                if candidate in KNOWN_PHRASES:
                    matched_phrase = (candidate, length)
                    break
        if matched_phrase:
            merged.append(matched_phrase[0])
            i += matched_phrase[1]
        else:
            merged.append(tokens[i])
            i += 1

    # ── Step 2: Filter tokens — keep only real skill tokens ───────────────
    keywords = []
    for tok in merged:
        tok = tok.strip().replace('cplusplus','c++').replace('csharp','c#') \
                         .replace('dotnet','.net')
        if not tok:
            continue
        # Skip pure numbers
        if re.match(r'^\d+$', tok):
            continue
        # Single char: only allow known single-char tech ('c', 'r')
        if len(tok) == 1 and tok not in _TECH_SINGLE:
            continue
        # Skip stop words (checks every word in a multi-word phrase too)
        tok_words = tok.split()
        if all(w in _STOP for w in tok_words):
            continue
        if tok in _STOP:
            continue
        keywords.append(tok)

    # Deduplicate preserving order
    seen, unique = set(), []
    for k in keywords:
        if k not in seen:
            seen.add(k)
            unique.append(k)

    return unique, language_trigger


def _kw_in_resume(kw, resume_lower):
    """
    Word-boundary keyword matching — prevents false positives like:
      'dl'  matching 'handled', 'ideally', 'model'  ← was happening before
      'ml'  matching 'html', 'gmail', 'email'
      'c'   matching every word containing the letter c
      'ai'  matching 'training', 'domain'

    Rules:
      - Single-token terms (dl, ml, c, r): MUST match as a whole word \b..\b
      - Multi-word phrases (deep learning, machine learning): each word at boundary
        AND the words must appear as a consecutive phrase
    """
    equivalents = expand_abbreviation(kw)
    for eq in equivalents:
        eq_lower = eq.lower().strip()
        words = eq_lower.split()
        if len(words) == 1:
            # Whole-word match only — \bdl\b does NOT match 'handled'
            if re.search(r'\b' + re.escape(eq_lower) + r'\b', resume_lower):
                return True
        else:
            # Multi-word phrase: try exact consecutive match first
            phrase_pat = r'\b' + r'[\s\-]+'.join(re.escape(w) for w in words) + r'\b'
            if re.search(phrase_pat, resume_lower):
                return True
            # Also accept if all words appear within 80 chars of each other
            positions = []
            for w in words:
                m = re.search(r'\b' + re.escape(w) + r'\b', resume_lower)
                if m:
                    positions.append(m.start())
                else:
                    break
            else:
                if positions and (max(positions) - min(positions)) <= 80:
                    return True
    return False


def _display_keyword(kw):
    """
    Convert a keyword to a clean display form.
    If it's an abbreviation, show full form + abbreviation.
    e.g. 'ml' → 'Machine Learning (ML)'
         'nlp' → 'Natural Language Processing (NLP)'
         'python' → 'Python'
         'natural language processing' → 'Natural Language Processing'
    """
    kw_lower = kw.lower().strip()

    # Title-case the keyword
    def _title(s):
        # Handle special cases
        special = {'ai', 'ml', 'nlp', 'dl', 'cv', 'rl', 'ui', 'ux', 'sql',
                   'html', 'css', 'php', 'aws', 'gcp', 'api', 'sdk', 'orm',
                   'dsa', 'oop', 'tdd', 'bdd', 'ci', 'cd', 'llm', 'nlp',
                   'etl', 'eda', 'bi', 'erp', 'crm', 'qa', 'qc', 'pm',
                   'k8s', 'jwt', 'ssl', 'tls', 'rn', 'ios', 'js', 'ts',
                   'vs', 'ide', 'vcs', 'vm', 'os', 'db', 'mba'}
        words = s.split()
        result = []
        for w in words:
            if w.lower() in special:
                result.append(w.upper())
            else:
                result.append(w.capitalize())
        return ' '.join(result)

    # If it's a known abbreviation, show: "Full Form (ABBR)"
    if kw_lower in ABBR_MAP:
        # Find the best full form (longest one that's not the abbr itself)
        full_forms = [f for f in ABBR_MAP[kw_lower] if f != kw_lower and len(f) > len(kw_lower)]
        if full_forms:
            best_full = max(full_forms, key=len)
            return f"{_title(best_full)} ({kw.upper()})"

    # Otherwise just title-case it
    return _title(kw_lower)


def find_matched_missing(resume_text, job_description):
    """
    Returns (matched_keywords, missing_keywords, detected_languages).
    Uses abbreviation expansion so JD shortforms match full forms in resume
    and vice versa. When JD contains language-trigger phrases, all detected
    languages in the resume are treated as matched skills.
    Keywords are returned in display form (e.g. 'ML' → 'Machine Learning (ML)').
    """
    resume_lower = resume_text.lower()
    jd_keywords, language_trigger = extract_keywords_from_jd(job_description)
    detected_langs = detect_languages_in_resume(resume_text)

    matched, missing = [], []
    for kw in jd_keywords:
        display = _display_keyword(kw)
        if _kw_in_resume(kw, resume_lower):
            matched.append(display)
        else:
            missing.append(display)

    # If JD asks for "technical knowledge" / "various languages", boost score
    # by adding detected languages as matched skills
    if language_trigger and detected_langs:
        for lang in detected_langs[:10]:
            if lang not in matched:
                matched.append(lang)

    return matched[:20], missing[:15], detected_langs


# ──────────────────────────────────────────────────────────────────────────────
# SCORING ENGINE
# ──────────────────────────────────────────────────────────────────────────────

def _semantic_score(resume_text, job_desc):
    """
    Multi-strategy semantic similarity — maximised for accuracy.

    Strategy:
    1. Full JD vs full resume (global alignment)
    2. Each JD sentence vs best matching resume chunk (local alignment)
    3. Keyword-context boost: for each JD keyword, find the resume sentence
       that best matches it and average those scores
    Final = weighted blend of all three strategies.
    Returns 0-100 or None if model unavailable.
    """
    model = _get_model()
    if model == "unavailable":
        return None
    try:
        from sentence_transformers import util as st_util

        # Split resume into meaningful chunks (sentences / bullet lines)
        resume_chunks = [
            c.strip() for c in re.split(r'[\n\r\.!?]+', resume_text)
            if len(c.strip()) > 15
        ][:80]   # cap for performance
        if not resume_chunks:
            return 0.0

        # Split JD into sentences
        jd_sents = [
            s.strip() for s in re.split(r'[\n\r\.!?]+', job_desc)
            if len(s.strip()) > 8
        ]
        if not jd_sents:
            jd_sents = [job_desc]

        chunk_embs = model.encode(resume_chunks, convert_to_tensor=True,
                                  show_progress_bar=False)

        # ── Strategy 1: Full JD vs full resume ───────────────────────────
        jd_emb      = model.encode(job_desc, convert_to_tensor=True,
                                   show_progress_bar=False)
        sims_all    = st_util.cos_sim(jd_emb, chunk_embs)[0].cpu().tolist()
        top3_avg    = float(np.mean(sorted(sims_all, reverse=True)[:3]))

        # ── Strategy 2: Per-sentence alignment ───────────────────────────
        jd_sent_embs = model.encode(jd_sents, convert_to_tensor=True,
                                    show_progress_bar=False)
        sent_sims    = st_util.cos_sim(jd_sent_embs, chunk_embs)
        # For each JD sentence, find the best matching resume chunk
        per_sent_best = [float(row.max()) for row in sent_sims]
        sent_avg      = float(np.mean(per_sent_best)) if per_sent_best else 0.0

        # ── Strategy 3: Keyword-context scoring ──────────────────────────
        # Extract tech keywords from JD and score how well the resume
        # covers each of them semantically
        kws, _ = extract_keywords_from_jd(job_desc)
        kw_scores = []
        if kws:
            kw_texts = list({k.replace('-',' ') for k in kws})[:20]
            kw_embs  = model.encode(kw_texts, convert_to_tensor=True,
                                    show_progress_bar=False)
            kw_sims  = st_util.cos_sim(kw_embs, chunk_embs)
            for row in kw_sims:
                kw_scores.append(float(row.max()))
        kw_ctx_avg = float(np.mean(kw_scores)) if kw_scores else top3_avg

        # ── Weighted blend ────────────────────────────────────────────────
        # 40% per-sentence (most precise), 35% global, 25% keyword-context
        raw = 0.40 * sent_avg + 0.35 * top3_avg + 0.25 * kw_ctx_avg

        # Normalise: cosine sim range for tech resumes ≈ 0.10 – 0.60
        # Map to 0–100, clamp edges
        lo, hi = 0.10, 0.58
        normalised = (raw - lo) / (hi - lo)
        return round(max(0.0, min(1.0, normalised)) * 100, 2)

    except Exception as e:
        print(f"[ATS] Semantic error: {e}")
        return None


def _tfidf_score(resume_text, job_desc):
    """0-100 TF-IDF cosine similarity."""
    try:
        vec = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
        mat = vec.fit_transform([preprocess_text(resume_text), preprocess_text(job_desc)])
        return round(float(sklearn_cosine(mat[0:1], mat[1:2])[0][0]) * 100, 2)
    except Exception:
        return 0.0


def _keyword_match_score(matched_keywords, total_keywords):
    """Score based on fraction of JD keywords found in resume."""
    if total_keywords == 0:
        return 0.0
    return round((len(matched_keywords) / total_keywords) * 100, 2)


# ── MAIN SCORING FUNCTION ────────────────────────────────────────────────────

def calculate_match_score(resume_text, job_description):
    """
    Returns (match_score: float 0-100 rounded to 2dp, match_details: dict).

    SCORING FORMULA:
    ─────────────────
    • 55% Keyword Match   — Most important: did resume contain the exact skills?
    • 25% Semantic Score  — Did the meaning/context align?
    • 20% TF-IDF Score    — Vocabulary overlap

    This ensures:
    ✓ "I need python and canva" → resume with both scores much higher than one with only python
    ✓ "Choose candidate with technical knowledge" → detects languages from resume
    ✓ Short NL JDs work correctly
    ✓ Structured JDs also work correctly
    """
    if not resume_text or not job_description:
        return 0.0, {}

    matched_terms, missing_terms, detected_langs = find_matched_missing(resume_text, job_description)
    total_kw = len(matched_terms) + len(missing_terms)

    kw_score    = _keyword_match_score(matched_terms, total_kw)
    tfidf_score = _tfidf_score(resume_text, job_description)
    sem_score   = _semantic_score(resume_text, job_description)

    if sem_score is not None:
        # Base: 50% keyword + 35% semantic + 15% tfidf
        # Keyword score is PRIMARY — someone who matches all keywords MUST rank higher
        raw = (0.50 * kw_score) + (0.35 * sem_score) + (0.15 * tfidf_score)
        method = "semantic+keyword"

        # Keyword completeness bonus — critical for correct ranking
        # Candidate with 3/3 keywords MUST beat 2/3, regardless of semantic score
        if total_kw > 0:
            kw_rate = len(matched_terms) / total_kw
            if   kw_rate >= 1.00: raw += 20   # 100% keywords matched → big bonus
            elif kw_rate >= 0.80: raw += 10   # 80%+
            elif kw_rate >= 0.60: raw += 4    # 60%+
    else:
        raw = (0.70 * kw_score) + (0.30 * tfidf_score)
        sem_score = 0.0
        method = "keyword_only"

    final_score = round(min(float(raw), 100.0), 2)

    # Top matching sentences (context display)
    top_sentences = []
    try:
        model = _get_model()
        if model != "unavailable":
            from sentence_transformers import util as st_util
            job_emb = model.encode(job_description, convert_to_tensor=True)
            sents = [s.strip() for s in resume_text.split('.') if len(s.strip()) > 20][:40]
            if sents:
                s_embs = model.encode(sents, convert_to_tensor=True)
                sims = st_util.cos_sim(job_emb, s_embs)[0].cpu().tolist()
                ranked = sorted(zip(sents, sims), key=lambda x: x[1], reverse=True)
                top_sentences = [s for s, _ in ranked[:3]]
    except Exception:
        pass

    match_rate = round((len(matched_terms) / max(total_kw, 1)) * 100, 1)

    match_details = {
        'important_terms':        list(dict.fromkeys(matched_terms + missing_terms)),
        'matched_terms':          matched_terms,
        'missing_terms':          missing_terms,
        'detected_languages':     detected_langs,
        'match_percentage':       final_score,
        'semantic_score':         round(float(sem_score), 2),
        'keyword_score':          round(kw_score, 2),
        'tfidf_score':            round(tfidf_score, 2),
        'match_method':           method,
        'match_rate':             match_rate,
        'top_matching_sentences': top_sentences,
    }

    return final_score, match_details


# ── SUMMARY GENERATOR ────────────────────────────────────────────────────────

def generate_resume_summary(resume_text, match_score, details):
    if not resume_text:
        return "No resume content available."

    matched  = details.get("matched_terms", [])
    missing  = details.get("missing_terms", [])
    langs    = details.get("detected_languages", [])
    parts    = []

    openings = [
        "Profile evaluation indicates:",
        "Candidate assessment shows:",
        "Resume analysis reveals:",
        "ATS evaluation summary:"
    ]
    parts.append(random.choice(openings))

    if matched:
        parts.append(random.choice([
            f"Strong technical exposure in {', '.join(matched[:5])}.",
            f"Demonstrates competency in {', '.join(matched[:5])}.",
            f"Relevant expertise detected in {', '.join(matched[:5])}."
        ]))
    else:
        parts.append("No significant job-specific keywords were detected.")

    if langs and len(langs) > 2:
        parts.append(f"Programming languages detected: {', '.join(langs[:6])}.")

    if missing:
        parts.append(random.choice([
            f"Lacks emphasis on: {', '.join(missing[:4])}.",
            f"Key skills not found: {', '.join(missing[:4])}."
        ]))

    if match_score >= 75:
        verdict = random.choice([
            "Highly competitive match — strongly recommended.",
            "Excellent alignment with the role.",
            "Profile strongly fits the job requirements."
        ])
    elif match_score >= 50:
        verdict = random.choice([
            "Moderate alignment with job expectations.",
            "Reasonable compatibility — worth reviewing.",
            "Potential candidate with acceptable skill match."
        ])
    elif match_score >= 25:
        verdict = "Some relevant skills present but gaps remain."
    else:
        verdict = random.choice([
            "Limited alignment — detailed review advised.",
            "Low compatibility detected.",
        ])

    parts.append(verdict)
    parts.append(f"ATS Score: {match_score}%.")
    return " ".join(parts)


# ── RANK RESUMES ─────────────────────────────────────────────────────────────

def rank_resumes(resumes, job_description, top_n=5):
    if not resumes or not job_description:
        return []
    scored = []
    for resume in resumes:
        score, details = calculate_match_score(resume.get('text', ''), job_description)
        summary = generate_resume_summary(resume.get('text', ''), score, details)
        scored.append({
            'id':       resume.get('id'),
            'filename': resume.get('filename', ''),
            'score':    score,
            'details':  details,
            'summary':  summary,
        })
    scored.sort(key=lambda x: x['score'], reverse=True)
    return scored[:top_n]
