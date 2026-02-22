import pandas as pd
import json
import numpy as np

def load_irt_scores(irt_file_path):
    """
    Load IRT scores from the JSON file
    """
    with open(irt_file_path, 'r') as f:
        irt_data = json.load(f)
    return irt_data

def get_question_difficulty(question_id, difficulties):
    """
    Get difficulty score for a specific question
    """
    # Print for debugging
    print(f"Looking for question ID: {question_id}")
    print(f"Available IDs in difficulties: {list(difficulties.keys())[:5]}...")
    
    # Try different formats of the question ID
    str_id = str(int(question_id)) if not pd.isna(question_id) else None
    if str_id in difficulties:
        return difficulties[str_id]
    
    # If not found, try the original ID
    str_id_original = str(question_id)
    if str_id_original in difficulties:
        return difficulties[str_id_original]
    
    return None

def compare_difficulties(q1_score, q2_score):
    """
    Compare two question difficulties and return which one is harder
    Returns: 1 if q1 is harder, 2 if q2 is harder, 0 if equal
    """
    if q1_score is None or q2_score is None:
        return None
    if q1_score > q2_score:
        return 1
    elif q2_score > q1_score:
        return 2
    return 0

def main():
    # Load data
    excel_file = "/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/verification_comparison_1.xlsx"
    irt_file = "/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/irt_scores.json"
    
    print("Loading data...")
    # Load Excel data
    df = pd.read_excel(excel_file)
    
    # Print sample of question IDs from Excel
    print("\nSample question IDs from Excel:")
    print("q1_id samples:", df['q1_id'].head().tolist())
    print("q2_id samples:", df['q2_id'].head().tolist())
    
    # Load IRT scores
    print("\nLoading IRT scores...")
    irt_data = load_irt_scores(irt_file)
    
    # Print sample of question IDs from JSON
    print("\nSample question IDs from JSON:")
    for model in ['1PL_IRT', '2PL_IRT', 'Multi_IRT']:
        print(f"{model} question IDs (first 5):", list(irt_data['question_difficulties'][model].keys())[:5])
    
    # Get difficulties for each IRT model from the question_difficulties section
    difficulties_1pl = irt_data['question_difficulties']['1PL_IRT']
    difficulties_2pl = irt_data['question_difficulties']['2PL_IRT']
    difficulties_multi = irt_data['question_difficulties']['Multi_IRT']
    
    print("\nProcessing first few question difficulties for debugging...")
    # Process just a few rows first for debugging
    debug_df = df.head()
    for index, row in debug_df.iterrows():
        print(f"\nProcessing row {index}:")
        print(f"q1_id: {row['q1_id']}")
        print(f"q2_id: {row['q2_id']}")
        q1_score = get_question_difficulty(row['q1_id'], difficulties_1pl)
        q2_score = get_question_difficulty(row['q2_id'], difficulties_1pl)
        print(f"1PL scores - q1: {q1_score}, q2: {q2_score}")
    
    print("\nProcessing all question difficulties...")
    # Add new columns for each IRT model
    # 1PL IRT
    df['1pl_q1_score'] = df['q1_id'].apply(lambda x: get_question_difficulty(x, difficulties_1pl))
    df['1pl_q2_score'] = df['q2_id'].apply(lambda x: get_question_difficulty(x, difficulties_1pl))
    df['1pl_pred'] = df.apply(lambda row: compare_difficulties(row['1pl_q1_score'], row['1pl_q2_score']), axis=1)
    
    # 2PL IRT
    df['2pl_q1_score'] = df['q1_id'].apply(lambda x: get_question_difficulty(x, difficulties_2pl))
    df['2pl_q2_score'] = df['q2_id'].apply(lambda x: get_question_difficulty(x, difficulties_2pl))
    df['2pl_pred'] = df.apply(lambda row: compare_difficulties(row['2pl_q1_score'], row['2pl_q2_score']), axis=1)
    
    # Multi IRT
    df['multi_q1_score'] = df['q1_id'].apply(lambda x: get_question_difficulty(x, difficulties_multi))
    df['multi_q2_score'] = df['q2_id'].apply(lambda x: get_question_difficulty(x, difficulties_multi))
    df['multi_pred'] = df.apply(lambda row: compare_difficulties(row['multi_q1_score'], row['multi_q2_score']), axis=1)
    
    # Print some sample data to verify
    print("\nSample of processed data:")
    print(df[['q1_id', 'q2_id', '1pl_q1_score', '1pl_q2_score', '1pl_pred']].head())
    
    # Calculate agreement with human judgments for each IRT model
    human_cols = ['Haoyu Xie', 'Hezhiyuan', 'Jinhong Zhang', 'Kai Zhang', 'Ruihan Li', 
                 'Wenjin Bian', 'Xiang Meng', 'Xingjian Hu', 'Yuze Zhu', 'Zehong Ren']
    
    print("\nCalculating agreements...")
    for irt_type in ['1pl_pred', '2pl_pred', 'multi_pred']:
        agreements = []
        for human_col in human_cols:
            # Convert predictions to same format as human judgments
            agreement = (df[irt_type] == df[human_col]).mean()
            agreements.append(agreement)
        avg_agreement = np.mean(agreements)
        print(f"Average agreement for {irt_type}: {avg_agreement:.4f}")
    
    # Save the updated DataFrame
    output_file = "/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/human_alignment_with_irt.xlsx"
    df.to_excel(output_file, index=False)
    print(f"\nResults saved to {output_file}")
    
    # Print value counts for predictions to verify distribution
    print("\nDistribution of predictions:")
    for pred_col in ['1pl_pred', '2pl_pred', 'multi_pred']:
        print(f"\n{pred_col}:")
        print(df[pred_col].value_counts())

if __name__ == '__main__':
    main() 