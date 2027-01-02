#===import module===
import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
import sys
import re
from tools import sourceformat as sf
from tools import ui



ui.tool_header("sunburst")

with st.expander("How to use this tool", expanded=False, icon=":material/menu_book:"):
     
        tab1, tab2, tab3, tab4 = st.tabs(["Prologue", "Steps", "Requirements", "Download"])
        with tab1:
            st.write("Sunburst's ability to present a thorough and intuitive picture of complex hierarchical data is an essential benefit. Librarians can easily browse and grasp the relationships between different levels of the hierarchy by employing sunburst visualizations. Sunburst visualizations can also be interactive, letting librarians and users drill down into certain categories or subcategories for further information. This interactive and visually appealing depiction improves the librarian's understanding of the collection and provides users with an engaging and user-friendly experience, resulting in improved information retrieval and decision-making.")
            
        with tab2:
            st.text("1. Put your CSV file.")
            st.text("2. You can set the range of years to see how it changed.")
            st.text("3. Pick the columns for the rings, from the centre outward. Any column works: type, source, year, region, survey answer and so on. For database exports, Document Type, Source title and Year are picked for you.")
            st.text("4. A slice's size is its number of records, or the total of a number column you pick. The colour shows the total of a number column, such as Cited by; the colour scale is centred on this weighted average:")
            st.code('avg = sum(a * weights) / sum(weights)', language='python')
            
        with tab3:
            st.write("Any columns work for the rings, from your own spreadsheet or a database export. For these exports, the usual columns are picked for you:")
            ui.grid_table("""
            +----------------+------------------------+--------------------------------------+
            |     Source     |       File Type        |     Column                           |
            +----------------+------------------------+--------------------------------------+
            | Scopus         | Comma-separated values | Source title,                        |
            |                | (.csv)                 | Document Type,                       |
            +----------------+------------------------| Cited by, Year                       |
            | Web of Science | Tab delimited file     |                                      |
            |                | (.txt)                 |                                      |
            +----------------+------------------------+--------------------------------------+
            | Lens.org       | Comma-separated values | Publication Year,                    |
            |                | (.csv)                 | Publication Type,                    | 
            |                |                        | Source Title,                        |
            |                |                        | Citing Works Count                   |
            +----------------+------------------------+--------------------------------------+
            | OpenAlex       | Comma-separated values | publication_year,                    |
            |                | (.csv)                 | cited_by_count,                      | 
            |                |                        | type,                                |
            |                |                        | primary_location.source.display_name |
            +----------------+------------------------+--------------------------------------+
            | Hathitrust     | .json                  | htid(Hathitrust ID)                  |
            +----------------+------------------------+--------------------------------------+
            """)          

        with tab4:  
            st.subheader(':blue[Sunburst]', anchor=False)
            st.text("Click the camera icon on the top right menu (you may need to hover your cursor within the visualization)")
            st.markdown("![Downloading visualization](https://raw.githubusercontent.com/manika-lamba/library-tools/main/images/download_bertopic.jpg)")
            st.subheader(":blue[Download table as CSV]", anchor=False)
            st.text("Hover cursor over table, and click download arrow")
            st.markdown("![Downloading table](https://raw.githubusercontent.com/manika-lamba/library-tools/refs/heads/main/images/tablenetwork.png)")
    
ui.step(1, "Upload your file", "CSV, TXT, JSON, TAR.GZ, XML, XLS or XLSX · up to 100 MB")

#===clear cache===
def reset_all():
    st.cache_data.clear()

#===check type===
@st.cache_data(ttl=3600, scope="session")
def get_ext(extype):
    extype = uploaded_file.name
    return extype

@st.cache_data(ttl=3600, scope="session")
def upload(extype):
    papers = pd.read_csv(uploaded_file)
    #lens.org
    if 'Publication Year' in papers.columns:
        papers.rename(columns={'Publication Year': 'Year', 'Citing Works Count': 'Cited by',
                               'Publication Type': 'Document Type', 'Source Title': 'Source title'}, inplace=True)
    elif "About the data" in papers.columns[0]:
        papers = sf.dim(papers)
        col_dict = {'MeSH terms': 'Keywords',
        'PubYear': 'Year',
        'Times cited': 'Cited by',
        'Publication Type': 'Document Type'
        }
        papers.rename(columns=col_dict, inplace=True)
    elif "ids.openalex" in papers.columns:
        papers.rename(columns={'publication_year': 'Year', 'cited_by_count': 'Cited by',
                               'type': 'Document Type', 'primary_location.source.display_name': 'Source title'}, inplace=True)
    return papers

@st.cache_data(ttl=3600, scope="session")
def conv_txt(extype):
    if("PMID" in (uploaded_file.read()).decode()):
        uploaded_file.seek(0)
        papers = sf.medline(uploaded_file)
        return papers
    col_dict = {'TI': 'Title',
            'SO': 'Source title',
            'DE': 'Author Keywords',
            'DT': 'Document Type',
            'AB': 'Abstract',
            'TC': 'Cited by',
            'PY': 'Year',
            'ID': 'Keywords Plus',
            'rights_date_used': 'Year'}
    uploaded_file.seek(0)
    papers = pd.read_csv(uploaded_file, sep='\t')
    if("htid" in papers.columns):
        papers = sf.htrc(papers)
    papers.rename(columns=col_dict, inplace=True)
    return papers


@st.cache_data(ttl=3600, scope="session")
def conv_json(extype):
    col_dict={'title': 'title',
    'rights_date_used': 'Year',
    'content_provider_code': 'Document Type',
    'Keywords':'Source title'
    }
    keywords = pd.read_json(uploaded_file)
    keywords = sf.htrc(keywords)
    keywords['Cited by'] = keywords.groupby(['Keywords'])['Keywords'].transform('size')
    keywords.rename(columns=col_dict,inplace=True)
    return keywords

def conv_pub(extype):
    if (get_ext(extype)).endswith('.tar.gz'):
        bytedata = extype.read()
        keywords = sf.readPub(bytedata)
    elif (get_ext(extype)).endswith('.xml'):
        bytedata = extype.read()
        keywords = sf.readxml(bytedata)
    keywords['Cited by'] = keywords.groupby(['Keywords'])['Keywords'].transform('size')
    st.write(keywords)
    return keywords

@st.cache_data(ttl=3600, scope="session")
def readxls(file):
    papers = pd.read_excel(uploaded_file, sheet_name=0, engine='openpyxl')
    if "About the data" in papers.columns[0]:
        papers = sf.dim(papers)
        col_dict = {'MeSH terms': 'Keywords',
        'PubYear': 'Year',
        'Times cited': 'Cited by',
        'Publication Type': 'Document Type'
        }
        papers.rename(columns=col_dict, inplace=True)
    
    return papers

#===Read data===
uploaded_file = st.file_uploader('Upload your file', label_visibility='collapsed', type=['csv', 'txt', 'json', 'tar.gz', 'xml', 'xls', 'xlsx'], on_change=reset_all)

if uploaded_file is not None:
    try:
        extype = get_ext(uploaded_file)
        if extype.endswith('.csv'):
             papers = upload(extype) 
        elif extype.endswith('.txt'):
             papers = conv_txt(extype)
        elif extype.endswith('.json'):
            papers = conv_json(extype)
        elif extype.endswith('.tar.gz') or extype.endswith('.xml'):
            papers = conv_pub(uploaded_file)
        elif extype.endswith(('.xls', '.xlsx')):
            papers = readxls(uploaded_file)

        tab1, tab2 = st.tabs(["📈 Generate visualization", "📓 Recommended Reading"])

        with tab1:
            #===sunburst===
            papers = papers.copy()
            all_cols = list(papers.columns)
            num_cols = [c for c in all_cols if pd.api.types.is_numeric_dtype(papers[c])]

            #===rings: any columns, centre to edge===
            default_rings = [c for c in ['Document Type', 'Source title', 'Year'] if c in all_cols]
            rings = st.multiselect(
                'Rings, from the centre outward',
                all_cols, default=default_rings, max_selections=4,
                help='Pick 1 to 4 columns. Each ring splits the slices of the ring inside it by the values of one column, such as type, source, year, region or survey answer.')

            c1, c2 = st.columns(2)
            size_opts = ['Number of records'] + [c for c in num_cols if c not in rings]
            size_by = c1.selectbox('Slice size', size_opts,
                help='Number of records counts the rows in each slice. A number column adds up its values instead.')
            color_opts = ['None'] + [c for c in num_cols if c not in rings]
            color_default = color_opts.index('Cited by') if 'Cited by' in color_opts else 0
            color_by = c2.selectbox('Colour by', color_opts, index=color_default,
                help='Colours each slice by the total of a number column, such as citations.')

            #===filters===
            if 'Year' in num_cols and papers['Year'].notna().any():
                MIN, MAX = int(papers['Year'].min()), int(papers['Year'].max())
                if MAX > MIN:
                    YEAR = st.slider('Year', min_value=MIN, max_value=MAX, value=(MIN, MAX))
                    papers = papers[papers['Year'].between(YEAR[0], YEAR[1])]
            if 'Source title' in all_cols:
                stitle = st.selectbox('Focus on a source', sorted(papers['Source title'].dropna().astype(str).unique()), index=None)
                if stitle:
                    papers = papers[papers['Source title'].astype(str).str.contains(stitle, case=False, na=False, regex=False)]
            with st.expander("Filtering settings"):
                select_col = st.selectbox("Column to filter from", all_cols)
                filtered_keys = st.text_input("Words to filter by, separated with semicolons (;)")
                invert_keys = st.toggle("Keep only rows with these words (off: remove them)")
            keylist = [k.strip() for k in filtered_keys.split(";") if k.strip()]
            if keylist:
                hit = papers[select_col].astype(str).str.contains('|'.join(map(re.escape, keylist)), case=False, na=False)
                papers = papers[hit] if invert_keys else papers[~hit]

            def vis_sunburst(data, rings, size_by, color_by):
                vis = data[rings].copy()
                for c in rings:
                    vis[c] = data[c].astype('string').fillna('(blank)').str.strip().replace('', '(blank)')
                    vis[c] = vis[c].str.replace(r'\.0$', '', regex=True) if c in num_cols else vis[c]
                vis['_size'] = 1 if size_by == 'Number of records' else pd.to_numeric(data[size_by], errors='coerce').fillna(0)
                aggs = {'_size': 'sum'}
                if color_by != 'None':
                    vis['_color'] = pd.to_numeric(data[color_by], errors='coerce').fillna(0)
                    aggs['_color'] = 'sum'
                viz = vis.groupby(rings).agg(aggs).reset_index()
                viz = viz[viz['_size'] > 0]
                size_name = 'total records' if size_by == 'Number of records' else size_by
                viz = viz.rename(columns={'_size': size_name, '_color': color_by})
                if color_by != 'None':
                    mid = np.average(viz[color_by], weights=viz[size_name]) if viz[size_name].sum() > 0 else None
                    fig = px.sunburst(viz, path=rings, values=size_name, color=color_by,
                                      color_continuous_scale='RdBu', color_continuous_midpoint=mid)
                else:
                    fig = px.sunburst(viz, path=rings, values=size_name)
                fig.update_layout(height=800)
                return fig, viz

            if not rings:
                st.info('Pick at least one column for the rings.', icon="ℹ️")
            elif papers.empty:
                st.warning('No rows are left after filtering. Widen the year range or change the filters.', icon="⚠️")
            elif st.button("Submit"):
                leaves = papers[rings].astype(str).drop_duplicates().shape[0]
                if leaves > 3000:
                    st.warning(f'The outer ring has {leaves:,} slices, so it may be slow and hard to read. Try fewer rings or a column with fewer distinct values.', icon="⚠️")
                fig, viz = vis_sunburst(papers, rings, size_by, color_by)
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(viz, hide_index=True)

        with tab2:
            st.markdown('**numpy.average — NumPy v1.24 Manual. (n.d.). Numpy.Average — NumPy v1.24 Manual.** https://numpy.org/doc/stable/reference/generated/numpy.average.html')
            st.markdown('**Sunburst. (n.d.). Sunburst Charts in Python.** https://plotly.com/python/sunburst-charts/')
            
    except:
        st.error("Please ensure that your file is correct. Please contact us if you find that this is an error.", icon="🚨")
        st.stop()
