import os
import base64
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
from groq import Groq
from search import SearchEngine

# Load environment variables
load_dotenv()

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max limit

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Initialize Search Engine
search_engine = SearchEngine()

# Initialize Groq Client
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def process():
    if 'photo' not in request.files:
        return redirect(request.url)
    
    file = request.files['photo']
    user_desc = request.form.get('description', '')

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # 1. Analyze image with Groq (Llama 3.2 Vision)
        try:
            base64_image = encode_image(filepath)
            
            prompt = f"""
            Analyze this image of a person and the following description provided by them: "{user_desc}".
            
            Provide a detailed visual description of the person, focusing on their physical traits (approximate age, hair color/style, build) and their current style vibe. 
            Then, suggest a specific fashion style, clothing items, brands, and general aesthetic that would suit them best based on their look and their own description.
            
            Format the output as a cohesive paragraph suitable for a profile description. Please respond in French.
            """

            chat_completion = client.chat.completions.create(
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}", 
                                },
                            },
                        ],
                    }
                ],
                model="meta-llama/llama-4-scout-17b-16e-instruct",
            )
            
            analysis_text = chat_completion.choices[0].message.content
            
        except Exception as e:
            print(f"Error calling Groq API: {e}")
            analysis_text = f"Could not analyze image. Using user description only. Error: {str(e)}"

        # 2. Search for recommendations based on the analysis
        # Combine user desc and AI analysis for better search context
        search_query = f"{user_desc} {analysis_text}"
        recommendations = search_engine.get_recommendations(search_query)

        return render_template(
            'results.html', 
            user_photo=filepath.replace('\\', '/'), # Fix windows path for browser
            analysis=analysis_text,
            recommendations=recommendations
        )

    return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True, port=5000)
