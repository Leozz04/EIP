import os, json, logging
from config.Servers import Server

def write_jsonl(data, jsonl_file_path, mode="w"):
    # dataset is a list, each of the item is json-serilizable
    assert isinstance(data, list)
    if not os.path.exists(os.path.dirname(jsonl_file_path)):
        os.makedirs(os.path.dirname(jsonl_file_path))
    with open(jsonl_file_path, mode) as f:
        for item in data:
            f.write(json.dumps(item) + '\n')


def json_loader(path):
    res = []
    if os.path.exists(path):
        with open(path, "r") as file:
            try:
                res = json.load(file)
                return res
            except json.JSONDecodeError:
                # If the file is not a valid JSON object, try to parse each line
                file.seek(0)
                for line in file:
                    try:
                        # Parse each line as a JSON object
                        json_object = json.loads(line)
                        res.append(json_object)
                    except json.JSONDecodeError as e:
                        print(f"Error decoding JSON: {e} {path}")
                return res
    else:
        print(f"No such directory {path}")
        return





def get_dir_info(input_dir):
    list = []
    for root, dirs, files in os.walk(input_dir):
        return root, dirs, files


def get_model_list(input_dir):
    root, dirs, files = get_dir_info(input_dir)
    model_paths = []
    t_models = 0
    for dir in dirs:
        temp_dir = root + dir
        sub_root, sub_dirs, sub_files = get_dir_info(temp_dir)
        print(sub_dirs)
        print(sub_root)
        for sub_dir in sub_dirs:
            temp_dir2 = sub_root + "/" + sub_dir
            model_root, model_dirs, model_files = get_dir_info(temp_dir2)
            model_paths.append(model_root)
        t_models += len(sub_dirs)
    model_paths = sorted(model_paths)
    return model_paths


def setup_logging(model_name):
    log_save_path = os.path.join(Server().base_path, "log", f'{model_name}.log')
    logger = logging.getLogger(model_name)  # Use a named logger for this model
    try:
        if not os.path.exists(os.path.dirname(log_save_path)):
            os.makedirs(os.path.dirname(log_save_path), exist_ok=True)

        # Only set up basic config once for this logger
        if not logger.hasHandlers():
            logger.setLevel(logging.INFO)

            # File handler for logging to a file
            file_handler = logging.FileHandler(log_save_path)
            file_handler.setLevel(logging.INFO)
            file_handler.setFormatter(logging.Formatter('%(asctime)s - %(processName)s - %(levelname)s - %(message)s'))
            logger.addHandler(file_handler)

            # StreamHandler for logging to console
            console_handler = logging.StreamHandler()
            console_handler.setLevel(logging.INFO)
            console_handler.setFormatter(
                logging.Formatter('%(asctime)s - %(processName)s - %(levelname)s - %(message)s'))
            logger.addHandler(console_handler)

    except Exception as e:
        logger.error(f"Failed to set up logging: {e}")

    return logger
