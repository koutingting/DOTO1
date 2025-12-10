# File Utilities for DOTO Tracker

import os
import glob


def safe_path(path):
    """Ensure path is safe"""
    return path.replace('\\', '/')


def isfile(path):
    """Check if path is a file"""
    return os.path.isfile(path)


def isfolder(path):
    """Check if path is a folder"""
    return os.path.isdir(path)


def fileparts(file_path):
    """Split file path into folder, name, and extension"""
    folder, name_ext = os.path.split(file_path)
    name, ext = os.path.splitext(name_ext)
    return folder, name, ext


def mkdir_if_missing(dir_path):
    """Create directory if it doesn't exist"""
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)


def load_list_from_folder(folder_path, recursive=False):
    """Load list of files from folder"""
    if not os.path.exists(folder_path):
        return []
    
    if recursive:
        file_list = glob.glob(folder_path + '/**/*', recursive=True)
    else:
        file_list = glob.glob(folder_path + '/*')
    
    # Filter out directories
    file_list = [f for f in file_list if os.path.isfile(f)]
    
    return file_list