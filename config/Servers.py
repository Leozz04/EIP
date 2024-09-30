import os


class Server:
    def __init__(self):
        if self.check_server():
            self.base_path = self.set_base_path('delta')
        elif not self.check_server():
            self.base_path = self.set_base_path('local')
        else:
            raise Exception("Unknown server type")

    def check_server(self):
        delta_path = "/scratch/bcwg"
        local_path = "/Users/Leo"
        if os.path.exists(delta_path):
            return True
        elif os.path.exists(local_path):
            return False
        else:
            raise Exception("Unknown server type")
    def set_base_path(self, server_type):
        # Define base paths for different server types
        base_paths = {
            'delta': '/scratch/bcwg/Metabench/repo',
            'local': self.get_project_root()
        }
        return base_paths.get(server_type, 'Unknown server type')

    def get_project_root(self):
        current_path = os.path.dirname(os.path.abspath(__file__))
        while not os.path.exists(os.path.join(current_path, 'setup.py')) and current_path != os.path.dirname(
                current_path):
            current_path = os.path.dirname(current_path)
        return current_path

    def __str__(self):
        return f"Server Type Base Path: {self.base_path}"



