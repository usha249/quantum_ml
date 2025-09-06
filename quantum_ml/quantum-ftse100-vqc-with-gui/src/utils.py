import os

def project_path(*parts):
    here = os.path.dirname(os.path.dirname(__file__))  # project root
    return os.path.join(here, *parts)
