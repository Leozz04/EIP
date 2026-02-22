import numpy as np
from Experiments.Algorithm.RankLLM import compute_stationary_distributions_bipartite


class QuestionMatrixGenerator:
    def __init__(self):
        self.strong_models = [0, 1]  # 前两个是强模型
        self.weak_models = [2, 3, 4]  # 后三个是弱模型
        self.total_questions = 100
        self.difficulty_levels = {
            'simple': {'range': (0, 75), 'strong_correct': 2},
            'medium': {'range': (75, 95), 'strong_correct': 1},
            'hard': {'range': (95, 100), 'strong_correct': 0}
        }

    def generate_matrix(self):
        np.random.seed(42)
        matrix = np.zeros((self.total_questions, 5), dtype=int)

        # 生成简单题
        self._generate_difficulty(matrix, 'simple')
        # 生成中等题
        self._generate_difficulty(matrix, 'medium')
        # 生成难题
        self._generate_difficulty(matrix, 'hard')

        self._post_process(matrix)
        return matrix

    def _generate_difficulty(self, matrix, difficulty):
        start, end = self.difficulty_levels[difficulty]['range']
        required_correct = self.difficulty_levels[difficulty]['strong_correct']

        for q in range(start, end):
            # 处理强模型
            if required_correct == 2:
                matrix[q, self.strong_models] = 1
            else:
                correct_strong = np.random.choice(self.strong_models,
                                                  required_correct + 1,
                                                  replace=False)
                matrix[q, correct_strong] = 1

            # 处理弱模型
            if difficulty == 'hard':
                matrix[q, self.weak_models] = 0
            else:
                for m in self.weak_models:
                    matrix[q, m] = np.random.choice([0, 1],
                                                    p=[0.3, 0.7] if difficulty == 'simple' else [0.5, 0.5])

            # 确保至少有一个模型正确
            if np.all(matrix[q] == 0):
                matrix[q, np.random.choice(5)] = 1

        return matrix

    def _post_process(self, matrix):
        # 确保每个问题都有正确和错误
        for q in range(self.total_questions):
            if np.all(matrix[q] == 1):
                matrix[q, np.random.choice(self.weak_models)] = 0
            elif np.all(matrix[q] == 0):
                matrix[q, np.random.choice(self.strong_models)] = 1

    def classify_difficulty(self, pi_q):
        """根据pi_q值分类题目难度"""
        pi_q_scaled = (pi_q - pi_q.min()) / (pi_q.max() - pi_q.min()) * 100
        difficulty_dict = {}

        for idx, score in enumerate(pi_q_scaled):
            if score <= 39:
                difficulty = 'simple'
            elif score <= 79:
                difficulty = 'medium'
            else:
                difficulty = 'hard'
            difficulty_dict[idx] = {
                'score': round(score, 2),
                'difficulty': difficulty
            }
        return difficulty_dict


if __name__ == '__main__':
    generator = QuestionMatrixGenerator()
    matrix = generator.generate_matrix()

    # 验证输出
    print("模型总正确题数:", matrix.sum(axis=0))
    print("\n难度区域验证:")
    print("简单题(0-74) 强模型正确数:",
          matrix[:75, generator.strong_models].sum(axis=0))
    print("简单题(0-74) 弱模型正确数:",
          matrix[:75, generator.weak_models].sum(axis=0))
    print("中等题(75-94)强模型正确数:",
          matrix[75:95, generator.strong_models].sum(axis=0))
    print("中等题(75-94)弱模型正确数:",
            matrix[75:95, generator.weak_models].sum(axis=0))
    print("难题(95-99) 强模型正确数:",
            matrix[95:, generator.strong_models].sum(axis=0))
    print("难题(95-99) 弱模型正确数:",
          matrix[95:, generator.weak_models].sum(axis=0))


    # 计算平稳分布
    pi_q, pi_m = compute_stationary_distributions_bipartite(matrix)
    print(matrix)
    # 分类题目难度
    difficulty_classification = generator.classify_difficulty(pi_q)
    print(difficulty_classification)
    # 输出示例
    print("\n前10题的难度分类:")
    for q in range(10):
        info = difficulty_classification[q]
        print(f"问题{q}: 难度分{info['score']:.1f} → {info['difficulty']}")

    print("\n模型平稳分布排名:", np.argsort(pi_m)[::-1])