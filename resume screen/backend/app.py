# AI-Powered Resume Screening Tool Backend
# Flask app entry point

from flask import Flask, request, jsonify, send_from_directory, render_template, redirect, url_for, flash, session
from flask_cors import CORS
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from functools import wraps
import os
import logging
import json
import csv
import sqlite3
from datetime import datetime
from io import StringIO
import uuid
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from groq import Groq
import ats_utils  # Import the ATS utilities
from dotenv import load_dotenv, set_key

# Load environment variables
load_dotenv()

# Initialize extensions
login_manager = LoginManager()
login_manager.login_view = 'login'

# Database setup
def get_db_connection():
    conn = sqlite3.connect('resume_screener.db')
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_db_connection() as conn:
        # Users table
        conn.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Resume history table
        conn.execute('''
            CREATE TABLE IF NOT EXISTS resume_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                job_title TEXT,
                match_score REAL,
                filepath TEXT,
                processed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        ''')
        
        # Migrations to add pipeline tracking
        try:
            conn.execute('ALTER TABLE resume_history ADD COLUMN status TEXT DEFAULT "New"')
        except sqlite3.OperationalError:
            pass
        try:
            conn.execute('ALTER TABLE resume_history ADD COLUMN notes TEXT DEFAULT ""')
        except sqlite3.OperationalError:
            pass
        
        # Job templates table
        conn.execute('''
            CREATE TABLE IF NOT EXISTS job_templates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                description TEXT NOT NULL,
                is_public BOOLEAN DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        ''')
        
        # Analytics table
        conn.execute('''
            CREATE TABLE IF NOT EXISTS analytics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                action TEXT NOT NULL,
                details TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        ''')
        
        # Recruiter sessions (login/logout tracking)
        conn.execute('''
            CREATE TABLE IF NOT EXISTS recruiter_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                login_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                logout_time TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        ''')
        
        # Scan history tracking
        conn.execute('''
            CREATE TABLE IF NOT EXISTS scan_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                session_id INTEGER,
                resumes_scanned INTEGER DEFAULT 0,
                scan_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id),
                FOREIGN KEY (session_id) REFERENCES recruiter_sessions (id)
            )
        ''')
        
        conn.commit()

# Initialize database tables
init_db()

# User model
class User(UserMixin):
    def __init__(self, user_id, username, email):
        self.id = user_id
        self.username = username
        self.email = email

@login_manager.user_loader
def load_user(user_id):
    conn = get_db_connection()
    user = conn.execute('SELECT * FROM users WHERE id = ?', (user_id,)).fetchone()
    conn.close()
    if user is None:
        return None
    return User(user['id'], user['username'], user['email'])

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not current_user.is_authenticated:
            return redirect(url_for('login', next=request.url))
        return f(*args, **kwargs)
    return decorated_function

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY') or 'dev-key-123'
app.config['SESSION_COOKIE_SECURE'] = False  # Set to True in production with HTTPS
app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'

# Initialize extensions
CORS(app, supports_credentials=True, origins=['http://localhost:3000', 'http://localhost:5000'])
login_manager.init_app(app)
@login_manager.unauthorized_handler
def unauthorized_callback():
    if request.path.startswith('/api/'):
        return jsonify({'error': 'Authentication required'}), 401
    return redirect(url_for('login', next=request.url))

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'pdf', 'docx', 'png', 'jpg', 'jpeg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Ensure upload directory exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'ok',
        'service': 'resume-screener-api',
        'version': '1.0.0'
    })

@app.route('/api/upload', methods=['POST'])
@login_required
def upload_resume():
    """Handle multiple resume file uploads and job matching"""
    try:
        logger.info("Received upload request")
        
        # Check if the post request has the file part and job description
        if 'resume' not in request.files:
            logger.error("No file part in the request")
            return jsonify({'error': 'No file part'}), 400
            
        if 'job_description' not in request.form:
            logger.error("No job description provided")
            return jsonify({'error': 'Job description is required'}), 400
        
        files = request.files.getlist('resume')
        job_desc = request.form['job_description']
        
        if not files or not any(files):
            logger.error("No files selected")
            return jsonify({'error': 'No files selected'}), 400
        
        results = []
        
        for file in files:
            file_result = {'filename': file.filename, 'error': None}
            
            if file.filename == '':
                file_result['error'] = 'Empty filename'
                results.append(file_result)
                continue
                
            if not allowed_file(file.filename):
                file_result['error'] = f'Invalid file type: {file.filename}. Allowed types: pdf, docx, doc'
                results.append(file_result)
                continue
            
            # Process the file
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            
            try:
                file.save(filepath)
                logger.info(f"File saved to {filepath}")
                
                # Parse resume
                resume_text = ats_utils.parse_resume(filepath)
                
                # ── Contact extraction — uses full-document scan ──────
                # extract_contacts_from_resume scans the ENTIRE document
                # for ALL-CAPS names, emails, and phone numbers — handles
                # PDFs where columns extract in wrong order (skills before name)
                contact_info = ats_utils.extract_contacts_from_resume(resume_text)
                
                # Calculate match score with job description
                match_score, match_details = ats_utils.calculate_match_score(resume_text, job_desc)
                
                # Add contact info to match details
                match_details['contact'] = contact_info
                
                summary = ats_utils.generate_resume_summary(
    resume_text,
    match_score,
    match_details
)
                # Save to history
                conn = get_db_connection()
                cursor = conn.cursor()
                cursor.execute(
                    'INSERT INTO resume_history (user_id, filename, job_title, match_score) VALUES (?, ?, ?, ?)',
                    (current_user.id, filename, job_desc[:100], match_score)
                )
                conn.commit()
                
                file_result.update({
                    'success': True,
                    'match_score': round(float(match_score), 2),
                    'details': match_details,
                    'resume_id': cursor.lastrowid,
                    'contact_info': contact_info,
                    'name': contact_info.get('name', 'Not found'),
                    'email': contact_info.get('email', 'Not found'),
                    'phone': contact_info.get('phone', 'Not found'),
                    'summary': summary,
                    'matched_keywords': match_details.get('matched_terms', []),
                    'missing_keywords': match_details.get('missing_terms', []),
                    'detected_languages': match_details.get('detected_languages', []),
                    'match_rate': match_details.get('match_rate', 0),
                    'semantic_score': match_details.get('semantic_score', 0),
                    'keyword_score': match_details.get('keyword_score', 0),
                    'top_sentences': match_details.get('top_matching_sentences', []),
                    'match_method': match_details.get('match_method', 'keyword_only'),
                })
                logger.info(f"Processed {filename}. Match score: {match_score}")

            except Exception as e:
                logger.error(f"Error processing file {filename}: {str(e)}", exc_info=True)
                file_result['error'] = f'Error processing file: {str(e)}'

            finally:
                # Clean up the uploaded file (only once - fixes WinError 2)
                try:
                    if os.path.exists(filepath):
                        os.remove(filepath)
                        logger.info(f"Temporary file {filepath} removed")
                except Exception as e:
                    logger.warning(f"Could not remove temp file: {str(e)}")

                results.append(file_result)
        
        # Log to scan history if there's an active session
        processed_count = len([r for r in results if r.get('success')])
        if processed_count > 0:
            session_id = session.get('recruiter_session_id')
            if session_id:
                conn = get_db_connection()
                conn.execute(
                    'INSERT INTO scan_history (user_id, session_id, resumes_scanned) VALUES (?, ?, ?)',
                    (current_user.id, session_id, processed_count)
                )
                conn.commit()
                conn.close()

        # Return all results
        return jsonify({
            'success': True,
            'total_files': len(results),
            'processed': processed_count,
            'failed': len([r for r in results if r.get('error')]),
            'results': results
        })
            
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}", exc_info=True)
        return jsonify({
            'error': 'Internal server error',
            'details': str(e)
        }), 500

# ── RECRUITER DASHBOARD ─────────────────────────────────────────────────────
@app.route('/api/dashboard')
@login_required
def dashboard_stats():
    """Returns analytics for the recruiter dashboard."""
    conn = get_db_connection()
    
    # Total Resumes Scanned (lifetime)
    total_scans = conn.execute(
        'SELECT COUNT(*) as count FROM resume_history WHERE user_id = ?',
        (current_user.id,)
    ).fetchone()['count']
    
    # Last Login time
    last_login = conn.execute(
        'SELECT login_time FROM recruiter_sessions WHERE user_id = ? ORDER BY id DESC LIMIT 1',
        (current_user.id,)
    ).fetchone()
    
    # Sessions history (recent 5)
    sessions = conn.execute('''
        SELECT s.login_time, s.logout_time, 
               COALESCE(SUM(h.resumes_scanned), 0) as scanned_in_session
        FROM recruiter_sessions s
        LEFT JOIN scan_history h ON s.id = h.session_id
        WHERE s.user_id = ?
        GROUP BY s.id
        ORDER BY s.id DESC LIMIT 5
    ''', (current_user.id,)).fetchall()
    
    conn.close()
    
    return jsonify({
        'total_scanned_lifetime': total_scans,
        'current_status': 'Online' if session.get('recruiter_session_id') else 'Offline',
        'last_login': last_login['login_time'] if last_login else None,
        'recent_sessions': [dict(s) for s in sessions]
    })

@app.route('/')
def home():
    """Serve the home page"""
    return render_template('home.html')

@app.route('/screener')
def index():
    """Serve the resume screening interface"""
    return render_template('index.html')

@app.route('/api/info')
def api_info():
    """API information endpoint"""
    return jsonify({
        'service': 'AI Resume Screening Tool',
        'status': 'running',
        'endpoints': {
            'GET /': 'Home page',
            'GET /screener': 'Resume screening interface',
            'GET /api/health': 'Health check',
            'GET /api/info': 'API information',
            'POST /api/upload': 'Upload resume for screening'
        }
    })

# Authentication Routes
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        data = request.get_json()
        username = data.get('username')
        email = data.get('email')
        password = data.get('password')
        
        if not all([username, email, password]):
            return jsonify({'error': 'Missing required fields'}), 400
            
        hashed_password = generate_password_hash(password)
        
        try:
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute(
                'INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?)',
                (username, email, hashed_password)
            )
            user_id = cursor.lastrowid
            conn.commit()
            
            # Log the registration
            cursor.execute(
                'INSERT INTO analytics (user_id, action, details) VALUES (?, ?, ?)',
                (user_id, 'register', json.dumps({'username': username, 'email': email}))
            )
            conn.commit()
            
            # Log the user in
            user = User(user_id, username, email)
            login_user(user)
            
            return jsonify({
                'message': 'Registration successful',
                'user': {
                    'id': user_id,
                    'username': username,
                    'email': email
                }
            })
            
        except sqlite3.IntegrityError as e:
            conn.rollback()
            return jsonify({'error': 'Username or email already exists'}), 400
        finally:
            conn.close()
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        # Handle JSON API requests
        if request.is_json:
            data = request.get_json()
            username = data.get('username')
            password = data.get('password')
            
            conn = get_db_connection()
            user = conn.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()
            
            if user and check_password_hash(user['password_hash'], password):
                # Log the login
                cursor = conn.cursor()
                cursor.execute(
                    'INSERT INTO analytics (user_id, action) VALUES (?, ?)',
                    (user['id'], 'login')
                )
                
                # Start recruiter session
                cursor.execute(
                    'INSERT INTO recruiter_sessions (user_id) VALUES (?)',
                    (user['id'],)
                )
                session_id = cursor.lastrowid
                conn.commit()
                conn.close()
                
                user_obj = User(user['id'], user['username'], user['email'])
                login_user(user_obj)
                session['recruiter_session_id'] = session_id
                
                return jsonify({
                    'message': 'Login successful',
                    'user': {
                        'id': user['id'],
                        'username': user['username'],
                        'email': user['email']
                    },
                    'redirect': request.args.get('next', '/')
                })
            
            conn.close()
            return jsonify({'error': 'Invalid username or password'}), 401
        else:
            # Handle form submission from the login page
            username = request.form.get('username')
            password = request.form.get('password')
            
            conn = get_db_connection()
            user = conn.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()
            
            if user and check_password_hash(user['password_hash'], password):
                # Log the login
                cursor = conn.cursor()
                cursor.execute(
                    'INSERT INTO analytics (user_id, action) VALUES (?, ?)',
                    (user['id'], 'login')
                )
                
                # Start recruiter session
                cursor.execute(
                    'INSERT INTO recruiter_sessions (user_id) VALUES (?)',
                    (user['id'],)
                )
                session_id = cursor.lastrowid
                conn.commit()
                conn.close()
                
                user_obj = User(user['id'], user['username'], user['email'])
                login_user(user_obj)
                session['recruiter_session_id'] = session_id
                
                next_page = request.args.get('next')
                return redirect(next_page) if next_page else redirect(url_for('index'))
            
            conn.close()
            flash('Invalid username or password', 'error')
    
    # For GET requests or failed login attempts, show the login page
    return render_template('login.html', next=request.args.get('next', ''))

@app.route('/logout')
@login_required
def logout():
    # Log the logout
    conn = get_db_connection()
    conn.execute(
        'INSERT INTO analytics (user_id, action) VALUES (?, ?)',
        (current_user.id, 'logout')
    )
    
    # End recruiter session
    session_id = session.get('recruiter_session_id')
    if session_id:
        conn.execute(
            "UPDATE recruiter_sessions SET logout_time = CURRENT_TIMESTAMP WHERE id = ?",
            (session_id,)
        )
        session.pop('recruiter_session_id', None)
        
    conn.commit()
    conn.close()
    
    logout_user()
    return redirect(url_for('home'))

# Job Templates
@app.route('/api/templates', methods=['GET', 'POST'])
@login_required
def templates():
    if request.method == 'POST':
        data = request.get_json()
        title = data.get('title')
        description = data.get('description')
        is_public = data.get('is_public', False)
        
        if not all([title, description]):
            return jsonify({'error': 'Title and description are required'}), 400
            
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            'INSERT INTO job_templates (user_id, title, description, is_public) VALUES (?, ?, ?, ?)',
            (current_user.id, title, description, 1 if is_public else 0)
        )
        template_id = cursor.lastrowid
        conn.commit()
        
        # Log the template creation
        conn.execute(
            'INSERT INTO analytics (user_id, action, details) VALUES (?, ?, ?)',
            (current_user.id, 'template_created', json.dumps({'template_id': template_id, 'title': title}))
        )
        conn.commit()
        conn.close()
        
        return jsonify({
            'message': 'Template created successfully',
            'template_id': template_id
        }), 201
    
    # GET request - list templates
    is_public = request.args.get('public', 'false').lower() == 'true'
    
    conn = get_db_connection()
    if is_public:
        templates = conn.execute(
            'SELECT * FROM job_templates WHERE is_public = 1 OR user_id = ?',
            (current_user.id,)
        ).fetchall()
    else:
        templates = conn.execute(
            'SELECT * FROM job_templates WHERE user_id = ?',
            (current_user.id,)
        ).fetchall()
    
    templates_list = [dict(template) for template in templates]
    conn.close()
    
    return jsonify(templates_list)

# Resume History
@app.route('/api/history')
@login_required
def get_history():
    limit = request.args.get('limit', 10, type=int)
    offset = request.args.get('offset', 0, type=int)
    
    conn = get_db_connection()
    history = conn.execute(
        'SELECT * FROM resume_history WHERE user_id = ? ORDER BY processed_at DESC LIMIT ? OFFSET ?',
        (current_user.id, limit, offset)
    ).fetchall()
    
    total = conn.execute(
        'SELECT COUNT(*) as count FROM resume_history WHERE user_id = ?',
        (current_user.id,)
    ).fetchone()['count']
    
    conn.close()
    
    return jsonify({
        'items': [dict(item) for item in history],
        'total': total,
        'limit': limit,
        'offset': offset
    })

@app.route('/api/history/<int:resume_id>/pipeline', methods=['PUT'])
@login_required
def update_pipeline(resume_id):
    try:
        data = request.get_json()
        status = data.get('status')
        notes = data.get('notes')
        
        conn = get_db_connection()
        own_doc = conn.execute('SELECT id FROM resume_history WHERE id = ? AND user_id = ?', (resume_id, current_user.id)).fetchone()
        if not own_doc:
            conn.close()
            return jsonify({'error': 'Not found or unauthorized'}), 404
            
        update_fields = []
        params = []
        if status is not None:
            update_fields.append('status = ?')
            params.append(status)
        if notes is not None:
            update_fields.append('notes = ?')
            params.append(notes)
            
        if update_fields:
            params.append(resume_id)
            query = f"UPDATE resume_history SET {', '.join(update_fields)} WHERE id = ?"
            conn.execute(query, tuple(params))
            conn.commit()
            
        conn.close()
        return jsonify({'success': True, 'message': 'Pipeline updated'})
    except Exception as e:
        logger.error(f"Error updating pipeline: {e}")
        return jsonify({'error': str(e)}), 500

# Analytics
@app.route('/api/analytics')
@login_required
def get_analytics():
    time_range = request.args.get('range', '7d')  # 7d, 30d, 90d, all
    
    conn = get_db_connection()
    
    # Get activity summary
    activity_query = '''
        SELECT 
            DATE(created_at) as date,
            COUNT(*) as count
        FROM analytics 
        WHERE user_id = ? 
        GROUP BY DATE(created_at)
        ORDER BY date DESC
        LIMIT 30
    '''
    
    activity = conn.execute(activity_query, (current_user.id,)).fetchall()
    
    # Get action distribution
    actions_query = '''
        SELECT 
            action,
            COUNT(*) as count
        FROM analytics 
        WHERE user_id = ?
        GROUP BY action
        ORDER BY count DESC
    '''
    
    actions = conn.execute(actions_query, (current_user.id,)).fetchall()
    
    conn.close()
    
    return jsonify({
        'activity': [dict(item) for item in activity],
        'actions': [dict(item) for item in actions]
    })

# Export Data
@app.route('/api/export/<data_type>')
@login_required
def export_data(data_type):
    conn = get_db_connection()
    
    if data_type == 'history':
        data = conn.execute(
            'SELECT * FROM resume_history WHERE user_id = ?',
            (current_user.id,)
        ).fetchall()
        
        # Convert to CSV
        output = StringIO()
        writer = csv.writer(output)
        
        # Write header
        writer.writerow(['ID', 'Filename', 'Job Title', 'Match Score', 'Processed At'])
        
        # Write data
        for row in data:
            writer.writerow([
                row['id'],
                row['filename'],
                row['job_title'] or '',
                row['match_score'] or '',
                row['processed_at']
            ])
        
        output.seek(0)
        return (
            output.getvalue(),
            200,
            {
                'Content-Type': 'text/csv',
                'Content-Disposition': f'attachment; filename=resume_history_{datetime.now().strftime("%Y%m%d")}.csv'
            }
        )
    
    elif data_type == 'analytics':
        data = conn.execute(
            'SELECT * FROM analytics WHERE user_id = ?',
            (current_user.id,)
        ).fetchall()
        
        # Convert to CSV
        output = StringIO()
        writer = csv.writer(output)
        
        # Write header
        writer.writerow(['ID', 'Action', 'Details', 'Created At'])
        
        # Write data
        for row in data:
            writer.writerow([
                row['id'],
                row['action'],
                row['details'] or '',
                row['created_at']
            ])
        
        output.seek(0)
        return (
            output.getvalue(),
            200,
            {
                'Content-Type': 'text/csv',
                'Content-Disposition': f'attachment; filename=analytics_{datetime.now().strftime("%Y%m%d")}.csv'
            }
        )
    
    return jsonify({'error': 'Invalid export type'}), 400


# ── CONFIGURATION API ──────────────────────────────────────────────────────
@app.route('/api/save-config', methods=['POST'])
@login_required
def save_config():
    """Securely save API keys to .env file"""
    try:
        data = request.get_json()
        key_type = data.get('type')  # 'GEMINI' or 'SMTP'
        value = data.get('value')
        
        if not key_type or not value:
            return jsonify({'error': 'Type and value are required'}), 400
            
        env_path = '.env'
        # Ensure .env exists
        if not os.path.exists(env_path):
            with open(env_path, 'w') as f:
                f.write('')
        
        if key_type == 'GEMINI':
            set_key(env_path, 'GEMINI_API_KEY', value)
            os.environ['GEMINI_API_KEY'] = value
        elif key_type == 'GROQ':
            set_key(env_path, 'GROQ_API_KEY', value)
            os.environ['GROQ_API_KEY'] = value
        elif key_type == 'SMTP_PASS':
            set_key(env_path, 'SMTP_APP_PASSWORD', value)
            os.environ['SMTP_APP_PASSWORD'] = value
        else:
            return jsonify({'error': 'Invalid config type'}), 400
            
        return jsonify({'message': f'{key_type} configuration saved successfully'})
    except Exception as e:
        logger.error(f"Error saving config: {str(e)}")
        return jsonify({'error': str(e)}), 500


# ── CHATBOT API (Google Gemini) ─────────────────────────────────────────────
@app.route('/api/chatbot', methods=['POST'])
def chatbot_api():
    try:
        data = request.get_json()
        message = data.get('message', '').strip()
        
        if not message:
            return jsonify({'error': 'Message cannot be empty'}), 400
            
        groq_key = os.environ.get('GROQ_API_KEY')
        
        if not groq_key:
            return jsonify({
                'reply': "AI is not configured. Please provide a Groq API key in the 'Setup AI' menu to enable the chatbot."
            })

        try:
            client = Groq(api_key=groq_key)
            completion = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": "You are ScreenerBot, a helpful AI assistant for the ResumeScreener platform. Keep your answers concise, professional, and friendly."},
                    {"role": "user", "content": message}
                ],
                temperature=0.7,
                max_tokens=1024,
                top_p=1,
                stream=False,
            )
            return jsonify({'reply': completion.choices[0].message.content})
        except Exception as e:
            logger.error(f"Groq API error: {e}")
            return jsonify({'error': f"Groq API error: {str(e)}"}), 500
        
    except Exception as e:
        logger.error(f'Chatbot error: {e}', exc_info=True)
        return jsonify({'error': str(e)}), 500


# ── SEND EMAIL TO CANDIDATE ─────────────────────────────────────────────────
@app.route('/api/send-email', methods=['POST'])
@login_required
def send_candidate_email():
    """Send a hiring email to a candidate.
    
    Gmail users: Use an App Password (NOT your regular Gmail password).
    Why? Google blocks regular passwords for third-party apps for security.
    How to get one: myaccount.google.com → Security → 2-Step Verification → App Passwords
    Takes 30 seconds to set up.
    
    Outlook/Hotmail users: Your regular password works fine.
    """
    try:
        data = request.get_json()
        candidate_name  = data.get('candidate_name', 'Candidate')
        candidate_email = data.get('candidate_email', '').strip()
        job_title       = data.get('job_title', 'the position')
        sender_name     = data.get('sender_name', current_user.username)
        custom_message  = data.get('custom_message', '')
        smtp_email      = data.get('smtp_email', '').strip()
        smtp_password   = data.get('smtp_password', '').strip()

        if not candidate_email:
            return jsonify({'error': 'Candidate email is required'}), 400

        # If no SMTP credentials provided, mock the email sending
        if not smtp_email or not smtp_password:
            # Log the action
            conn = get_db_connection()
            conn.execute(
                'INSERT INTO analytics (user_id, action, details) VALUES (?, ?, ?)',
                (current_user.id, 'email_sent_mock', json.dumps({'to': candidate_email, 'name': candidate_name}))
            )
            conn.commit()
            conn.close()
            return jsonify({'success': True, 'message': f'(Mock) Email sent to {candidate_email}'})

        # Auto-detect SMTP settings from email domain
        if 'outlook' in smtp_email or 'hotmail' in smtp_email or 'live' in smtp_email:
            smtp_host = 'smtp-mail.outlook.com'
            smtp_port = 587
        elif 'yahoo' in smtp_email:
            smtp_host = 'smtp.mail.yahoo.com'
            smtp_port = 587
        else:
            smtp_host = 'smtp.gmail.com'  # Default: Gmail
            smtp_port = 587

        # Build email
        msg = MIMEMultipart('alternative')
        msg['Subject'] = f'Interview Invitation – {job_title}'
        msg['From']    = smtp_email
        msg['To']      = candidate_email

        default_body = f"""Dear {candidate_name},

We are pleased to inform you that your profile has been shortlisted for the role of {job_title} through our AI-powered recruitment system.

{custom_message if custom_message else 'We were impressed by your qualifications and would like to schedule an interview at your earliest convenience.'}

Please reply to this email to confirm your availability or to ask any questions.

Best regards,
{sender_name}
ResumeScreener AI Hiring Team
"""
        html_body = f"""
<html><body style="font-family:Arial,sans-serif;color:#1a1f36;line-height:1.7;">
  <div style="max-width:560px;margin:0 auto;padding:24px;">
    <div style="background:linear-gradient(135deg,#4f6ef7,#7c3aed);border-radius:12px;padding:20px 24px;margin-bottom:24px;">
      <h2 style="color:white;margin:0;font-size:20px;">Interview Invitation</h2>
      <p style="color:rgba(255,255,255,0.8);margin:4px 0 0;font-size:13px;">{job_title}</p>
    </div>
    <p>Dear <strong>{candidate_name}</strong>,</p>
    <p>We are pleased to inform you that your profile has been shortlisted for the role of <strong>{job_title}</strong> through our AI-powered recruitment system.</p>
    <p>{custom_message if custom_message else 'We were impressed by your qualifications and would like to schedule an interview at your earliest convenience.'}</p>
    <p>Please reply to this email to confirm your availability or to ask any questions.</p>
    <hr style="border:none;border-top:1px solid #e2e8f5;margin:20px 0;">
    <p style="color:#64748b;font-size:12px;">Best regards,<br><strong>{sender_name}</strong><br>ResumeScreener AI Hiring Team</p>
  </div>
</body></html>
"""
        msg.attach(MIMEText(default_body, 'plain'))
        msg.attach(MIMEText(html_body, 'html'))

        # Send via SMTP
        with smtplib.SMTP(smtp_host, smtp_port) as server:
            server.ehlo()
            server.starttls()
            server.login(smtp_email, smtp_password)
            server.sendmail(smtp_email, candidate_email, msg.as_string())

        # Log the action
        conn = get_db_connection()
        conn.execute(
            'INSERT INTO analytics (user_id, action, details) VALUES (?, ?, ?)',
            (current_user.id, 'email_sent', json.dumps({'to': candidate_email, 'name': candidate_name}))
        )
        conn.commit()
        conn.close()

        return jsonify({'success': True, 'message': f'Email sent to {candidate_email}'})

    except smtplib.SMTPAuthenticationError:
        is_gmail = 'gmail' in smtp_email if 'smtp_email' in dir() else True
        if is_gmail:
            msg = ('Gmail login failed. Gmail requires an App Password — NOT your regular password. '
                   'Go to: myaccount.google.com → Security → 2-Step Verification → App Passwords → '
                   'Create one for "Mail" → use that 16-character password here.')
        else:
            msg = 'Login failed. Please check your email and password are correct.'
        return jsonify({'error': msg}), 401
    except smtplib.SMTPException as e:
        return jsonify({'error': f'SMTP error: {str(e)}'}), 500
    except Exception as e:
        logger.error(f'Email send error: {e}', exc_info=True)
        return jsonify({'error': f'Failed to send email: {str(e)}'}), 500


# Error handlers
@app.errorhandler(404)
def not_found_error(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(401)
def unauthorized_error(error):
    return jsonify({'error': 'Authentication required'}), 401

@app.errorhandler(403)
def forbidden_error(error):
    return jsonify({'error': 'Forbidden'}), 403

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory('templates', filename)

if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    os.makedirs('templates', exist_ok=True)
    logger.info("Starting Flask development server...")
    app.run(host='0.0.0.0', port=5000, debug=True)
