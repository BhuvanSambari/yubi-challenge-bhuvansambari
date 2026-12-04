"""Synthetic Indian corporate bond market used to produce evaluation data.

This package is the *data source only*. The valuation engine (``bondval``) must never
import it -- a test enforces that boundary so the model cannot peek at simulator settings.
"""
