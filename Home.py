"""Coconut Libtool: the app's entry point.

Sets up the page, the logo, the theme and the top navigation, then runs the page the
visitor asked for. The home page itself is views/home.py; each tool is a script in tool_pages/ (not pages/, which Streamlit would load on its own and skip this router).
Page addresses are the same as before (for example /FileChecker and /Topic_Modeling).
"""
import streamlit as st

from tools import ui

st.set_page_config(
    page_title="Coconut Libtool",
    page_icon=ui.image("logo-mark.png"),
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.logo(ui.image("logo-wordmark.png"), link=ui.SITE, icon_image=ui.image("logo-mark.png"), size="large")
ui.apply_theme()
ui.load_nltk()

page = ui.navigation("views/home.py")
page.run()
