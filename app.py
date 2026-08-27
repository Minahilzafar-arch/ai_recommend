from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Load dataset directly from raw_skills.csv
def load_role_dataset():
    return pd.read_csv('data/raw_skills.csv')

df_roles = load_role_dataset()
all_skills = sorted(list(set(" ".join(df_roles['Required_Skills']).split())))

@app.route('/')
def home():
    return render_template('index.html', skills=all_skills, roles=df_roles.to_dict(orient='records'))

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    selected_skills = data.get('skills', [])
    top_n = int(data.get('top_n', 3))

    if len(selected_skills) < 3:
        return jsonify({'error': 'Please select at least 3 skills to build feature vector density.'}), 400

    user_profile_str = " ".join(selected_skills)
    
    # 1. TF-IDF Vectorization
    vectorizer = TfidfVectorizer(stop_words='english')
    corpus = df_roles['Required_Skills'].tolist() + [user_profile_str]
    tfidf_matrix = vectorizer.fit_transform(corpus)

    item_vectors = tfidf_matrix[:-1]
    user_vector = tfidf_matrix[-1:]

    # 2. Cosine Similarity Calculation
    similarity_scores = cosine_similarity(user_vector, item_vectors).flatten()

    # 3. Process Scoring Data
    res_df = df_roles.copy()
    res_df['Match_Score'] = (similarity_scores * 100).round(2)
    
    all_scored_roles = res_df.sort_values(by='Match_Score', ascending=False)
    top_matches = all_scored_roles.head(top_n)

    # 4. Diagnostic Feature Weight Extraction
    feature_names = vectorizer.get_feature_names_out()
    user_vector_array = user_vector.toarray()[0]
    
    active_user_features = [
        {'term': feature_names[idx], 'weight': round(float(user_vector_array[idx]), 4)}
        for idx in np.where(user_vector_array > 0)[0]
    ]

    return jsonify({
        'top_matches': top_matches.to_dict(orient='records'),
        'chart_data': {
            'role_labels': all_scored_roles['Job_Role'].tolist(),
            'cosine_scores': all_scored_roles['Match_Score'].tolist(),
            'feature_terms': [f['term'] for f in active_user_features],
            'feature_weights': [f['weight'] for f in active_user_features]
        },
        'pipeline_details': {
            'user_skills': selected_skills,
            'active_features': active_user_features,
            'total_vocabulary_size': len(feature_names),
            'all_scored_roles': all_scored_roles.to_dict(orient='records')
        }
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)