# -*- coding: utf-8 -*-
"""
Created on Tue Apr 15 09:01:42 2025

@author: eedward5
"""

# my_sp2_params.py

import pandas as pd
import numpy as np

class MySP2Params:
    """
    Loads SP2 processing parameters from a TSV file and stores them as attributes.
    """

    def __init__(self, cal_file: str = None):
        if cal_file is not None:
            self.load_from_file(cal_file)

    def load_from_file(self, cal_file: str):
        df = pd.read_csv(cal_file, sep='\t')

        for param, value in zip(df["Name"], df["Value"]):
            # Convert string "np.inf" to actual np.inf
            if isinstance(value, str) and value.strip().lower() == 'np.inf':
                value = np.inf
            # Try to convert scientific notation and other numbers
            else:
                try:
                    value = float(value)
                except ValueError:
                    pass  # leave as string if it can't be converted
            setattr(self, param, value)

    def to_dict(self):
        return self.__dict__

    def __repr__(self):
        return f"MySP2Params({self.to_dict()})"
