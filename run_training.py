import os
import sys

# Set environment variables to prevent threading issues
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

# Force matplotlib to use non-interactive backend
import matplotlib
matplotlib.use('Agg')

# Now run the actual training script
exec(open('student_performance_dt.py').read())
