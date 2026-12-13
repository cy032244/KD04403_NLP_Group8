"""Harvey's M1 Data deliverable: clean the source and create post-based splits."""
import sys
from scripts.m1_pipeline import main
sys.argv = [sys.argv[0], 'split', *sys.argv[1:]]
main()
