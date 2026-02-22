from config.log import logger
#oe = open-ended
#0shot = 0-shot
#mcq = multiple choice question
#cot = Chain of thought
def OE_0shot_cot(subject, example):
    try:
        prompt = "You are a AI assistant. Answer the following question about {}.\n".format(subject)
        prompt += f"Question {example.q_id}:\n"
        question = example.question
        prompt += question + "\n"
        prompt += f"Let's think step by step.\n"
        return prompt
    except Exception as e:
        logger.error(f"Prompt Error while formatting example: {e}")

def MCQ_0shot_cot(subject, example):
    try:
        prompt = "You are a AI assistant. Answer the following question about {}.\n".format(subject)
        choices = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15"]
        prompt += f"Question {example.q_id}:\n"
        question = example.question
        prompt += question + "\n"
        prompt += "Options:\n"
        for i, opt in enumerate(example.options):
            prompt += "{}. {}\n".format(choices[i], opt)
            prompt += f"Let's think step by step\n"
        return prompt
    except Exception as e:
        logger.error(f"Prompt Error while formatting example: {e}")


english_answer_type_dict = {
    'Numerical': 'a numerical value',
    'Expression': 'an expression',
    'Equation': 'an equation',
    'Interval': 'an interval'
}


def get_single_answer_type_text(answer_type):
    if '-' in answer_type:  # No need now
        answer_type = answer_type[:answer_type.find('-')]
    for t in ['Numerical', 'Expression', 'Equation', 'Interval']:
        if t in answer_type:
            return english_answer_type_dict[t]
    exit(f'Error parsing answer type {answer_type}!')


def get_answer_type_text(answer_type, multiple_answer):
    if ('Need_human_evaluate' in answer_type) or (
            'Tuple' in answer_type):  # 'Tuple' has various meanings in different context, such as position or values of a series of variable, so it may lead to confusion to directly use 'tuple' in the prompt.
        full_answer_text = ''
    else:
        if not multiple_answer:
            answer_text = get_single_answer_type_text(answer_type)
            full_answer_text = f"The answer of The problem should be {answer_text}. "
        else:
            if ',' not in answer_type:  # Same answer type for all answers
                answer_text = get_single_answer_type_text(answer_type)
                full_answer_text = f'The problem has multiple answers, each of them should be {answer_text}. '
            else:
                answer_types = answer_type.split(',')
                answer_types = [get_single_answer_type_text(t) for t in answer_types]
                if len(set(answer_types)) == 1:
                    answer_text = answer_types[0]
                    full_answer_text = f'The problem has multiple answers, each of them should be {answer_text}. '
                else:
                    answer_text = ', '.join(answer_types)
                    full_answer_text = f'The problem has multiple answers, with the answers in order being {answer_text}. '
    return full_answer_text