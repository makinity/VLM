from flask import Flask, render_template, request
from PIL import Image
import base64
import io
import os
import re
import requests
from supabase import create_client, Client

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- Supabase Config ---
SUPABASE_URL = "https://xdqbzyejazbfpkbimmhq.supabase.co"
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# --- GROQ Config (Refined) ---
# NOTE: The Groq API is primarily for fast LLMs. For a VLM (Vision Model) 
# like the one implied by the code (handling image_base64), 
# the GROQ_ENDPOINT and MODEL_NAME structure must be correct for the specific 
# VLM hosted by Groq. The current model name looks custom/fictitious.
# Assuming this VLM access setup is correct for the user's Groq environment.
GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
MODEL_NAME = "meta-llama/llama-4-scout-17b-16e-instruct" 
# Use environment variable for security in production! 
API_KEY = os.getenv("GROQ_API_KEY")

def encode_image_to_base64(image):
    buffered = io.BytesIO()
    # Ensure image is in a format suitable for base64 encoding (e.g., JPEG or PNG)
    image.save(buffered, format="PNG") 
    return base64.b64encode(buffered.getvalue()).decode()

def extract_scores(response_text):
    # This function is fine, robust against different separator styles (—, :, -)
    pattern = r"\d+\.\s+.*?[—:-]\s*Score:\s*(\d+)"
    matches = re.findall(pattern, response_text)
    scores = [int(score) for score in matches[:7]]
    total_score = sum(scores) if len(scores) == 7 else None
    return scores, total_score

def query_vision_model(image_base64, filename):
    prompt_text = f"""
You are a senior software design instructor. Evaluate the GUI in this image ({filename}) based on the following rubric.

Rate each of the following criteria from 1 to 10 using the descriptions provided. Then return your response in the **exact structured format** shown below.

---

Rubric Descriptions:

1. **Visual Design / Aesthetics**
    - 1–3: Cluttered or inconsistent visuals; poor use of space and color
    - 4–6: Some visual balance, but inconsistent use of colors/fonts
    - 7–8: Clean, organized look with mostly consistent styling
    - 9–10: Highly polished, consistent, and visually professional

2. **Layout Consistency**
    - 1–3: Disjointed alignment; inconsistent spacing or component sizing
    - 4–6: Minor layout inconsistencies; usable but unrefined structure
    - 7–8: Well-aligned elements; layout feels organized
    - 9–10: Seamless alignment and perfect layout harmony

3. **Responsiveness**
    - 1–3: UI breaks on different screen sizes; unusable on mobile/tablet
    - 4–6: Some components adjust, but issues persist
    - 7–8: Layout adjusts well on most screen sizes with few issues
    - 9–10: Fully responsive; adapts smoothly across all devices

4. **Navigation & Flow**
    - 1–3: Hard to find information; confusing transitions
    - 4–6: Basic navigation works, but lacks clarity or logic
    - 7–8: Easy to follow with understandable navigation
    - 9–10: Seamless, intuitive flow with clear structure

5. **Clarity of Interface Elements**
    - 1–3: Buttons, labels, and icons are missing or unclear
    - 4–6: Most elements are understandable; some unclear
    - 7–8: Clear, labeled, and recognizable interface components
    - 9–10: All components are intuitive, accessible, and user-friendly

6. **Visual Feedback & Interactions**
    - 1–3: No feedback on user actions; feels unresponsive
    - 4–6: Some feedback present but inconsistent
    - 7–8: Timely and consistent visual/text feedback on actions
    - 9–10: Highly responsive; all interactions have clear feedback (e.g., loaders, animations)

7. **Accessibility Considerations**
    - 1–3: Low contrast, unreadable fonts, missing alt text
    - 4–6: Adequate readability, but accessibility is inconsistent
    - 7–8: Good contrast, readable text, and some accessible features
    - 9–10: Fully accessible; excellent contrast, fonts, alt text, keyboard-friendly

---

Please return your evaluation **strictly using this format**:

1. **Visual Design / Aesthetics** - Score: X
    - Justification: [your explanation]

2. **Layout Consistency** - Score: X
    - Justification: [your explanation]

3. **Responsiveness** - Score: X
    - Justification: [your explanation]

4. **Navigation & Flow** - Score: X
    - Justification: [your explanation]

5. **Clarity of Interface Elements** - Score: X
    - Justification: [your explanation]

6. **Visual Feedback & Interactions** - Score: X
    - Justification: [your explanation]

7. **Accessibility Considerations** - Score: X
    - Justification: [your explanation]

Suggestions for improvement:
1. [Suggestion 1]
2. [Suggestion 2]
"""
    
    # --- Groq/OpenAI Compatible Payload Structure (Refined for Vision) ---
    # The image is passed as part of the 'messages' content.
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_base64}"
                        }
                    }
                ]
            }
        ],
        "temperature": 0.0, # Use a low temperature for predictable, rubric-based output
        "stream": False
    }

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    try:
        response = requests.post(GROQ_ENDPOINT, headers=headers, json=payload)
        response.raise_for_status()
        
        # Extract the content from the response JSON
        return response.json()['choices'][0]['message']['content']
        
    except requests.RequestException as e:
        return f"Request failed: {e}"
    except KeyError:
        # Handle cases where the response structure is unexpected
        return f"Model response structure error: {response.text}"

# --- Flask Routes (Unchanged but included for completeness) ---
@app.route('/logs')
def logs():
    data = supabase.table("guievaluations") \
        .select("*") \
        .order("id", desc=True) \
        .execute().data
    return render_template("logs.html", evaluations=data)


@app.route('/', methods=['GET', 'POST'])
def index():
    results = []
    average_scores = []
    average_total_score = None
    cumulative_scores = [0] * 7
    total_overall_score = 0
    num_images = 0

    if request.method == 'POST':
        student_name = request.form.get('student_name', '').strip()
        files = request.files.getlist('images')

        for file in files:
            # Read image
            image = Image.open(file)
            image_base64 = encode_image_to_base64(image)

            # Get model evaluation
            evaluation = query_vision_model(image_base64, file.filename)
            scores, total_score = extract_scores(evaluation)

            # Upload image to Supabase storage
            file.seek(0)
            content_type = 'image/png'
            supabase.storage.from_('gui-images').upload(
                f'screenshots/{file.filename}',
                file.read(),
                {"content-type": content_type}
            )
            image_url = supabase.storage.from_('gui-images').get_public_url(f'screenshots/{file.filename}')

            # Save to Supabase DB
            if len(scores) == 7:
                cumulative_scores = [sum(x) for x in zip(cumulative_scores, scores)]
                total_overall_score += total_score
                num_images += 1

                supabase.table("guievaluations").insert({
                    "student_name": student_name,
                    "filename": file.filename,
                    "image_url": image_url,
                    "evaluation_text": evaluation,
                    "scores": scores,
                    "total_score": total_score
                }).execute()

            # Save locally if needed
            save_path = os.path.join(UPLOAD_FOLDER, file.filename)
            image.save(save_path)

            results.append({
                'filename': file.filename,
                'image_url': image_url,
                'evaluation': evaluation,
                'scores': scores,
                'overall_score': total_score
            })

        if num_images > 0:
            average_scores = [round(s / num_images, 2) for s in cumulative_scores]
            average_total_score = round(total_overall_score / num_images, 2)

    return render_template('index.html',
                            results=results,
                            average_scores=average_scores,
                            average_total_score=average_total_score)

if __name__ == '__main__':
    app.run(debug=True, port=5050)