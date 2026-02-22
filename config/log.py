import logging
import logging.config
import os

def setup_logging(log_file='global.log'):
    log_path = os.path.join(os.path.dirname(__file__), log_file)
    logging_config = {
        'version': 1,
        'disable_existing_loggers': False,
        'formatters': {
            'standard': {
                'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            },
        },
        'handlers': {
            'file': {
                'level': 'DEBUG',
                'class': 'logging.FileHandler',
                'filename': log_path,
                'formatter': 'standard',
            },
            'console': {
                'level': 'DEBUG',
                'class': 'logging.StreamHandler',
                'formatter': 'standard',
            },
        },
        'root': {
            'handlers': ['file', 'console'],
            'level': 'DEBUG',
        },
    }

    logging.config.dictConfig(logging_config)
    logger = logging.getLogger(__name__)
    return logger

# Initialize the logger
logger = setup_logging()