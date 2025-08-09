from flask import Flask, request, jsonify, make_response
from datetime import datetime
import uuid
import requests
import json
import os
import csv
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_API_KEY = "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"
CSV_FILE = "logs.csv"

QUESTION_PROMPT_TEMPLATE = """Generate a comprehensive assessment for {course_name} course with 15 multiple-choice questions in JSON format. 
The assessment should include:
- 5 easy questions (basic concepts)
- 5 medium questions (intermediate concepts)
- 5 difficult questions (advanced concepts)

For each question provide:
- A clear question text
- Four DISTINCT answer options (A, B, C, D)
- Exactly ONE correct answer (randomly assigned to A, B, C, or D)
- Difficulty level (easy, medium, or difficult)
- Question type as 'multiple-choice'
- Relevant topic area (front-end, back-end, database, etc.)

IMPORTANT:
1. Each question must have exactly one correct answer
2. The correct answer should be randomly assigned to A, B, C, or D
3. All options should be plausible but only one is correct
4. Options should be clearly distinct from each other

Return ONLY the JSON with this structure:
{{
  "assessment": {{
    "course_name": "{course_name}",
    "total_questions": 15,
    "questions": [
      {{
        "question_id": 1,
        "question": "Question text",
        "question_type": "multiple-choice",
        "difficulty": "easy/medium/difficult",
        "topic": "relevant topic area",
        "options": {{
          "A": "Option A",
          "B": "Option B",
          "C": "Option C",
          "D": "Option D"
        }},
        "correct_answer": "A"
      }}
    ]
  }}
}}"""

SINGLE_QUESTION_PROMPT_TEMPLATE = """Generate a single multiple-choice question for the {course_name} course with the specified difficulty level: {difficulty}. 
The question should include:
- A clear question text
- Four DISTINCT answer options (A, B, C, D)
- Exactly ONE correct answer (randomly assigned to A, B, C, or D)
- Question type as 'multiple-choice'
- Relevant topic area (front-end, back-end, database, etc.)

IMPORTANT:
1. The question must have exactly one correct answer
2. The correct answer should be randomly assigned to A, B, C, or D
3. All options should be plausible but only one is correct
4. Options should be clearly distinct from each other

Return ONLY the JSON with this structure:
{{
  "question": {{
    "question_id": 1,
    "question": "Question text",
    "question_type": "multiple-choice",
    "difficulty": "{difficulty}",
    "topic": "relevant topic area",
    "options": {{
      "A": "Option A",
      "B": "Option B",
      "C": "Option C",
      "D": "Option D"
    }},
    "correct_answer": "A"
  }}
}}"""

EVALUATION_PROMPT_TEMPLATE = """Evaluate the student's performance based on their answers to the {course_name} assessment. 
The assessment had 15 questions (5 easy, 5 medium, 5 difficult). 

Student's answers: {student_answers}
Correct answers: {correct_answers}

Calculate:
1. Total score out of 100
2. Breakdown by difficulty level (easy, medium, difficult)
3. Overall percentage
4. Pass/Fail status (passing is 50 or above)
5. Strengths and weaknesses based on topic areas

Return ONLY the JSON with this structure:
{{
  "evaluation": {{
    "course_name": "{course_name}",
    "total_questions": 15,
    "score_breakdown": {{
      "easy": {{
        "correct": 0,
        "total": 5,
        "percentage": 0
      }},
      "medium": {{
        "correct": 0,
        "total": 5,
        "percentage": 0
      }},
      "difficult": {{
        "correct": 0,
        "total": 5,
        "percentage": 0
      }}
    }},
    "overall_performance": {{
      "total_correct": 0,
      "total_questions": 15,
      "percentage": 0,
      "status": "pass/fail"
    }},
    "analysis": {{
      "strengths": ["list of strong areas"],
      "weaknesses": ["list of weak areas"]
    }}
  }}
}}"""

def create_response_metadata(request_id, status="success"):
    return {
        "request_id": str(request_id),
        "timestamp": datetime.utcnow().isoformat(),
        "api_version": "1.0.0",
        "status": status
    }

def create_error_response(error_message, status_code, request_id):
    return make_response(jsonify({
        "metadata": create_response_metadata(request_id, "error"),
        "error": {
            "message": error_message,
            "code": status_code
        }
    }), status_code)

def call_groq_api(prompt_content, request_id):
    try:
        headers = {
            'Authorization': f'Bearer {GROQ_API_KEY}',
            'Content-Type': 'application/json'
        }
        payload = {
            'messages': [{'role': 'user', 'content': prompt_content}],
            'model': 'llama-3.3-70b-versatile',
            'response_format': {'type': 'json_object'},
            'temperature': 0.7
        }
        response = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=45)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        raise Exception(f"Failed to connect to Groq API: {str(e)}")
    except json.JSONDecodeError as e:
        raise Exception(f"Invalid response from Groq API: {str(e)}")

def validate_question_response(response_data, single_question=False):
    if not isinstance(response_data, dict):
        raise ValueError("Response is not a JSON object")
    if 'choices' not in response_data or not response_data['choices']:
        raise ValueError("No choices in response")
    first_choice = response_data['choices'][0]
    if 'message' not in first_choice or 'content' not in first_choice['message']:
        raise ValueError("No message content in response")
    try:
        content = json.loads(first_choice['message']['content'])
    except json.JSONDecodeError as e:
        raise ValueError(f"Content is not valid JSON: {str(e)}")
    if single_question:
        if 'question' not in content:
            raise ValueError("Missing 'question' in content")
        question = content['question']
        if 'correct_answer' not in question:
            raise ValueError("Question missing correct_answer")
        correct = question['correct_answer']
        if correct not in ['A', 'B', 'C', 'D']:
            raise ValueError(f"Invalid correct_answer '{correct}' - must be A, B, C, or D")
        options = question.get('options', {})
        if not all(opt in options for opt in ['A', 'B', 'C', 'D']):
            raise ValueError("Question missing required options")
        if len(set(options.values())) < 4:
            raise ValueError("Question has duplicate options")
    else:
        if 'assessment' not in content:
            raise ValueError("Missing 'assessment' in content")
        if 'questions' not in content['assessment']:
            raise ValueError("Missing 'questions' in assessment")
        for question in content['assessment']['questions']:
            if 'correct_answer' not in question:
                raise ValueError(f"Question {question.get('question_id', 'unknown')} missing correct_answer")
            correct = question['correct_answer']
            if correct not in ['A', 'B', 'C', 'D']:
                raise ValueError(f"Invalid correct_answer '{correct}' - must be A, B, C, or D")
            options = question.get('options', {})
            if not all(opt in options for opt in ['A', 'B', 'C', 'D']):
                raise ValueError(f"Question {question.get('question_id', 'unknown')} missing required options")
            if len(set(options.values())) < 4:
                raise ValueError(f"Question {question.get('question_id', 'unknown')} has duplicate options")
    return content

def validate_evaluation_response(response_data):
    if not isinstance(response_data, dict):
        raise ValueError("Response is not a JSON object")
    if 'choices' not in response_data or not response_data['choices']:
        raise ValueError("No choices in response")
    first_choice = response_data['choices'][0]
    if 'message' not in first_choice or 'content' not in first_choice['message']:
        raise ValueError("No message content in response")
    try:
        content = json.loads(first_choice['message']['content'])
    except json.JSONDecodeError as e:
        raise ValueError(f"Content is not valid JSON: {str(e)}")
    if 'evaluation' not in content:
        raise ValueError("Missing 'evaluation' in content")
    return content

def init_csv():
    if not os.path.exists(CSV_FILE):
        with open(CSV_FILE, 'w', newline='') as csvfile:
            fieldnames = ['request_id', 'course_name', 'ip_address', 'violations', 'violations_log', 'terminated', 'geolocation', 'timestamp', 'evaluation']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()

def write_to_csv(log_data):
    init_csv()
    with open(CSV_FILE, 'a', newline='') as csvfile:
        fieldnames = ['request_id', 'course_name', 'ip_address', 'violations', 'violations_log', 'terminated', 'geolocation', 'timestamp', 'evaluation']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writerow({
            'request_id': log_data['request_id'],
            'course_name': log_data['course_name'],
            'ip_address': log_data['ip_address'],
            'violations': json.dumps(log_data['violations']),
            'violations_log': json.dumps(log_data['violations_log']),
            'terminated': log_data['terminated'],
            'geolocation': json.dumps(log_data['geolocation']),
            'timestamp': log_data['timestamp'],
            'evaluation': json.dumps(log_data['evaluation'])
        })

@app.route('/api/ping', methods=['HEAD', 'GET'])
def ping():
    request_id = uuid.uuid4()
    response_data = {
        "metadata": create_response_metadata(request_id),
        "data": {
            "message": "Ping successful",
            "timestamp": datetime.utcnow().isoformat()
        }
    }
    response = make_response(jsonify(response_data), 200)
    response.headers['Access-Control-Allow-Methods'] = 'HEAD, GET'
    return response

@app.route('/api/assessment/generate', methods=['POST'])
def generate_assessment():
    request_id = uuid.uuid4()
    if not request.is_json:
        return create_error_response("Request must be JSON", 415, request_id)
    try:
        data = request.get_json()
        course_name = data.get('course_name', 'Full Stack Web Development')
        if not course_name:
            return create_error_response("Missing course_name in request", 400, request_id)
        prompt = QUESTION_PROMPT_TEMPLATE.format(course_name=course_name)
        groq_response = call_groq_api(prompt, request_id)
        assessment_content = validate_question_response(groq_response)
        response_data = {
            "metadata": create_response_metadata(request_id),
            "data": {
                "assessment": assessment_content['assessment'],
                "generated_at": datetime.utcnow().isoformat()
            }
        }
        return make_response(jsonify(response_data), 200)
    except ValueError as e:
        return create_error_response(f"Invalid assessment content: {str(e)}", 502, request_id)
    except Exception as e:
        return create_error_response(f"Failed to generate assessment: {str(e)}", 500, request_id)

@app.route('/api/eth', methods=['GET'])
def get_eth_price():
    request_id = uuid.uuid4()
    try:
        response = requests.get('https://api.coingecko.com/api/v3/simple/price?ids=ethereum&vs_currencies=usd')
        response.raise_for_status()
        eth_price = response.json()['ethereum']['usd']
        response_data = {
            "metadata": create_response_metadata(request_id),
            "data": {
                "ethereum_price_usd": eth_price,
                "timestamp": datetime.utcnow().isoformat()
            }
        }
        return make_response(jsonify(response_data), 200)
    except Exception as e:
        return create_error_response(f"Failed to fetch ETH price: {str(e)}", 500, request_id)

@app.route('/api/assessment/question', methods=['POST'])
def generate_single_question():
    request_id = uuid.uuid4()
    if not request.is_json:
        return create_error_response("Request must be JSON", 415, request_id)
    try:
        data = request.get_json()
        course_name = data.get('course_name', 'Full Stack Web Development')
        difficulty = data.get('difficulty', 'easy')
        if not course_name:
            return create_error_response("Missing course_name in request", 400, request_id)
        if difficulty not in ['easy', 'medium', 'difficult']:
            return create_error_response("Invalid difficulty level. Must be 'easy', 'medium', or 'difficult'", 400, request_id)
        prompt = SINGLE_QUESTION_PROMPT_TEMPLATE.format(course_name=course_name, difficulty=difficulty)
        groq_response = call_groq_api(prompt, request_id)
        question_content = validate_question_response(groq_response, single_question=True)
        response_data = {
            "metadata": create_response_metadata(request_id),
            "data": {
                "question": question_content['question'],
                "generated_at": datetime.utcnow().isoformat()
            }
        }
        return make_response(jsonify(response_data), 200)
    except ValueError as e:
        return create_error_response(f"Invalid question content: {str(e)}", 502, request_id)
    except Exception as e:
        return create_error_response(f"Failed to generate question: {str(e)}", 500, request_id)

@app.route('/api/assessment/evaluate', methods=['POST'])
def evaluate_assessment():
    request_id = uuid.uuid4()
    
    # Check if request has JSON content
    if not request.is_json:
        return create_error_response("Request content must be application/json", 415, request_id)
    
    try:
        # Get raw data first for debugging
        raw_data = request.get_data(as_text=True)
        if not raw_data:
            return create_error_response("Empty request body", 400, request_id)
        
        # Now try to parse JSON
        try:
            data = request.get_json()
        except Exception as e:
            app.logger.error(f"Failed to parse JSON: {str(e)}")
            app.logger.error(f"Raw request data: {raw_data[:500]}")  # Log first 500 chars
            return create_error_response(f"Invalid JSON format: {str(e)}", 400, request_id)

        # Validate required fields
        required_fields = ['course_name', 'student_answers', 'correct_answers', 
                         'violations', 'violations_log', 'terminated', 'geolocation', 'ip_address']
        missing_fields = [field for field in required_fields if field not in data]
        if missing_fields:
            return create_error_response(f"Missing required fields: {', '.join(missing_fields)}", 400, request_id)

        # Validate student_answers and correct_answers structure
        student_answers = data['student_answers']
        correct_answers = data['correct_answers']
        if not isinstance(student_answers, dict) or not isinstance(correct_answers, dict):
            return create_error_response("student_answers and correct_answers must be objects", 400, request_id)
        
        # Check if answers cover 15 questions
        expected_questions = set(str(i) for i in range(1, 16))
        student_keys = set(student_answers.keys())
        correct_keys = set(correct_answers.keys())
        
        if student_keys != expected_questions:
            return create_error_response(
                f"student_answers must contain exactly 15 questions (1-15). Found: {len(student_keys)} questions", 
                400, 
                request_id
            )
        if correct_keys != expected_questions:
            return create_error_response(
                f"correct_answers must contain exactly 15 questions (1-15). Found: {len(correct_keys)} questions", 
                400, 
                request_id
            )

        # Validate answer values
        valid_answers = {'A', 'B', 'C', 'D'}
        invalid_student_answers = [
            qid for qid, ans in student_answers.items() 
            if ans not in valid_answers
        ]
        invalid_correct_answers = [
            qid for qid, ans in correct_answers.items() 
            if ans not in valid_answers
        ]
        
        if invalid_student_answers:
            return create_error_response(
                f"Invalid student answers for questions {', '.join(invalid_student_answers)}: must be A, B, C, or D", 
                400, 
                request_id
            )
        if invalid_correct_answers:
            return create_error_response(
                f"Invalid correct answers for questions {', '.join(invalid_correct_answers)}: must be A, B, C, or D", 
                400, 
                request_id
            )

        prompt = EVALUATION_PROMPT_TEMPLATE.format(
            course_name=data['course_name'],
            student_answers=json.dumps(data['student_answers']),
            correct_answers=json.dumps(data['correct_answers'])
        )
        
        try:
            groq_response = call_groq_api(prompt, request_id)
            evaluation_content = validate_evaluation_response(groq_response)
        except Exception as e:
            app.logger.error(f"Groq API error: {str(e)}")
            return create_error_response(f"Evaluation service unavailable: {str(e)}", 502, request_id)

        log_data = {
            "request_id": str(request_id),
            "course_name": data['course_name'],
            "ip_address": data['ip_address'],
            "violations": data['violations'],
            "violations_log": data['violations_log'],
            "terminated": data['terminated'],
            "geolocation": data['geolocation'],
            "timestamp": datetime.utcnow().isoformat(),
            "evaluation": evaluation_content['evaluation']
        }
        
        try:
            write_to_csv(log_data)
        except Exception as e:
            app.logger.error(f"Failed to write to CSV: {str(e)}")

        response_data = {
            "metadata": create_response_metadata(request_id),
            "data": {
                "evaluation": evaluation_content['evaluation'],
                "evaluated_at": datetime.utcnow().isoformat()
            }
        }
        return make_response(jsonify(response_data), 200)
        
    except Exception as e:
        app.logger.error(f"Unexpected error in evaluate_assessment: {str(e)}", exc_info=True)
        return create_error_response(f"Internal server error: {str(e)}", 500, request_id)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True)