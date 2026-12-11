import streamlit as st

from src.assignment1.conservation_page import render_conservation_connectivity_page

st.set_page_config(page_title="Assignment 1 Test - MAPK1", layout="wide")
render_conservation_connectivity_page()