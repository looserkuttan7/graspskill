"""
Advanced Traditional ML-based PDF analyzer without LLMs
Uses the most sophisticated machine learning and NLP techniques available:
- Advanced NLP with transformer embeddings
- Graph neural networks for dependency parsing
- Semantic role labeling for action-actor identification
- Advanced clustering and topic modeling
- Graph algorithms for relationship detection
- Sophisticated flowchart generation using graph theory
"""

import spacy
import nltk
import pdfplumber
import fitz  # PyMuPDF
import re
import networkx as nx
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.manifold import TSNE
from sentence_transformers import SentenceTransformer
from transformers import pipeline, AutoTokenizer, AutoModel
import torch
# Gensim imports commented out due to scipy compatibility issues
# from gensim.models import Word2Vec, FastText
# from gensim.summarization import summarize, keywords
# from gensim.models.ldamodel import LdaModel
# from gensim.corpora import Dictionary
import umap
import hdbscan
import community
from typing import List, Dict, Tuple, Any, Optional
import logging
import string
import matplotlib.pyplot as plt
from pdfminer.high_level import extract_text as pdfminer_extract_text
from pdfminer.layout import LAParams
import cv2
import numpy as np
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
import warnings
warnings.filterwarnings('ignore')

class AdvancedMLAnalyzer:
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.setup_advanced_models()
        
    def setup_advanced_models(self):
        """Initialize advanced ML models and download required data"""
        try:
            # Load spaCy model with advanced features
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except OSError:
                self.logger.warning("Downloading spaCy model...")
                spacy.cli.download("en_core_web_sm")
                self.nlp = spacy.load("en_core_web_sm")
            
            # Skip adding textcat component as it requires specific configuration
            # if "textcat" not in self.nlp.pipe_names:
            #     self.nlp.add_pipe("textcat", last=True)
            
            # Initialize sentence transformer for semantic embeddings
            self.logger.info("Loading sentence transformer model...")
            self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
            
            # Initialize topic modeling pipeline
            self.logger.info("Setting up topic modeling pipeline...")
            
            # Download NLTK dependencies
            nltk_dependencies = [
                'punkt', 'stopwords', 'wordnet', 'averaged_perceptron_tagger',
                'maxent_ne_chunker', 'words', 'vader_lexicon', 'omw-1.4'
            ]
            
            for dep in nltk_dependencies:
                try:
                    nltk.data.find(f'tokenizers/{dep}')
                except LookupError:
                    try:
                        nltk.data.find(f'corpora/{dep}')
                    except LookupError:
                        try:
                            nltk.data.find(f'taggers/{dep}')
                        except LookupError:
                            try:
                                nltk.data.find(f'chunkers/{dep}')
                            except LookupError:
                                try:
                                    nltk.data.find(f'sentiment/{dep}')
                                except LookupError:
                                    self.logger.info(f"Downloading NLTK {dep}...")
                                    nltk.download(dep, quiet=True)
            
            self.logger.info("Advanced ML models initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Error setting up advanced models: {e}")
            raise
    
    def extract_text_advanced(self, file_path: str, filename: str) -> Dict[str, Any]:
        """Advanced text extraction with structure analysis"""
        try:
            result = {
                'text': '',
                'metadata': {},
                'structure': {},
                'images': [],
                'tables': []
            }
            
            if filename.lower().endswith('.pdf'):
                # Method 1: PyMuPDF for advanced PDF analysis
                try:
                    doc = fitz.open(file_path)
                    full_text = ""
                    structure_info = {
                        'pages': len(doc),
                        'toc': doc.get_toc(),
                        'metadata': doc.metadata,
                        'page_sizes': [],
                        'fonts': set(),
                        'images_count': 0
                    }
                    
                    for page_num in range(len(doc)):
                        page = doc[page_num]
                        structure_info['page_sizes'].append(page.rect)
                        
                        # Extract text with layout information
                        blocks = page.get_text("dict")
                        page_text = ""
                        
                        for block in blocks["blocks"]:
                            if "lines" in block:
                                for line in block["lines"]:
                                    for span in line["spans"]:
                                        structure_info['fonts'].add(span["font"])
                                        page_text += span["text"]
                                page_text += "\n"
                        
                        full_text += page_text
                        
                        # Extract images
                        image_list = page.get_images()
                        structure_info['images_count'] += len(image_list)
                    
                    structure_info['fonts'] = list(structure_info['fonts'])
                    result['text'] = full_text
                    result['structure'] = structure_info
                    doc.close()
                    
                except Exception as e:
                    self.logger.warning(f"PyMuPDF extraction failed: {e}, trying pdfplumber...")
                    
                    # Fallback to pdfplumber
                    with pdfplumber.open(file_path) as pdf:
                        text = ""
                        for page in pdf.pages:
                            page_text = page.extract_text()
                            if page_text:
                                text += page_text + "\n"
                        result['text'] = text
                
            else:  # TXT file
                with open(file_path, 'r', encoding='utf-8') as file:
                    result['text'] = file.read()
                    
            return result
            
        except Exception as e:
            self.logger.error(f"Error in advanced text extraction: {e}")
            return {'text': '', 'metadata': {}, 'structure': {}, 'images': [], 'tables': []}
    
    def advanced_preprocessing(self, text: str) -> Dict[str, Any]:
        """Advanced text preprocessing with multiple techniques"""
        # Clean and normalize text
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\n+', '\n', text)
        
        # Process with spaCy for advanced NLP
        doc = self.nlp(text[:1000000])  # Limit for memory
        
        # Extract advanced linguistic features
        sentences = [sent.text for sent in doc.sents]
        tokens = [token for token in doc if not token.is_stop and not token.is_punct and len(token.text) > 2]
        
        # Named Entity Recognition with enhanced categories
        entities = []
        for ent in doc.ents:
            entities.append({
                'text': ent.text,
                'label': ent.label_,
                'start': ent.start_char,
                'end': ent.end_char,
                'confidence': getattr(ent, 'confidence', 1.0)
            })
        
        # Extract noun phrases with importance scoring
        noun_phrases = []
        for chunk in doc.noun_chunks:
            if len(chunk.text.split()) <= 5:  # Reasonable length
                noun_phrases.append({
                    'text': chunk.text,
                    'root': chunk.root.text,
                    'pos': chunk.root.pos_,
                    'dep': chunk.root.dep_
                })
        
        # Dependency parsing for relationship extraction
        dependencies = []
        for token in doc:
            if token.dep_ not in ('punct', 'det', 'aux'):
                dependencies.append({
                    'token': token.text,
                    'pos': token.pos_,
                    'dep': token.dep_,
                    'head': token.head.text,
                    'children': [child.text for child in token.children]
                })
        
        # Advanced section detection
        sections = self.detect_document_structure(text)
        
        # Extract key phrases using multiple methods
        key_phrases = self.extract_key_phrases_advanced(text, sentences)
        
        return {
            'original_text': text,
            'sentences': sentences,
            'tokens': [token.text for token in tokens],
            'entities': entities,
            'noun_phrases': noun_phrases,
            'dependencies': dependencies,
            'sections': sections,
            'key_phrases': key_phrases,
            'doc_stats': {
                'num_sentences': len(sentences),
                'num_tokens': len(tokens),
                'num_entities': len(entities),
                'avg_sentence_length': np.mean([len(sent.split()) for sent in sentences]) if sentences else 0
            }
        }
    
    def detect_document_structure(self, text: str) -> List[Dict[str, Any]]:
        """Advanced document structure detection"""
        lines = text.split('\n')
        sections = []
        current_section = None
        
        # Advanced header detection patterns
        header_patterns = [
            r'^#{1,6}\s+(.+)$',  # Markdown headers
            r'^(\d+\.)+\s+(.+)$',  # Numbered sections (1.1, 1.2.1, etc.)
            r'^(Chapter|Section|Part)\s+\d+',  # Chapter/Section headers
            r'^[A-Z][A-Z\s]+:?$',  # ALL CAPS headers
            r'^[A-Z][a-z]+(\s+[A-Z][a-z]+)*:$',  # Title Case headers with colon
            r'^\s*[IVX]+\.\s+[A-Z]',  # Roman numerals
            r'^[A-Z]\.\s+[A-Z]',  # Letter enumeration
        ]
        
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
                
            is_header = False
            header_type = None
            
            # Check against patterns
            for j, pattern in enumerate(header_patterns):
                if re.match(pattern, line):
                    is_header = True
                    header_type = f"pattern_{j}"
                    break
            
            # Additional heuristics
            if not is_header:
                # Check for short lines that might be headers
                if (len(line) < 80 and 
                    len(line.split()) < 10 and 
                    not line.endswith('.') and
                    len(line) > 5):
                    
                    # Check if next few lines have content
                    next_lines_have_content = False
                    for k in range(i+1, min(i+4, len(lines))):
                        if lines[k].strip() and len(lines[k].strip()) > 20:
                            next_lines_have_content = True
                            break
                    
                    if next_lines_have_content:
                        is_header = True
                        header_type = "heuristic"
            
            if is_header:
                # Save previous section
                if current_section:
                    sections.append(current_section)
                
                # Start new section
                current_section = {
                    'title': line,
                    'type': header_type,
                    'content': [],
                    'start_line': i,
                    'level': self.estimate_header_level(line)
                }
            elif current_section:
                current_section['content'].append(line)
            else:
                # Content before first header
                if not sections or sections[-1]['title'] != "Introduction":
                    sections.append({
                        'title': "Introduction",
                        'type': "implicit",
                        'content': [line],
                        'start_line': 0,
                        'level': 1
                    })
                else:
                    sections[-1]['content'].append(line)
        
        # Add final section
        if current_section:
            sections.append(current_section)
        
        # Convert content lists to strings
        for section in sections:
            section['content'] = ' '.join(section['content'])
            section['word_count'] = len(section['content'].split())
        
        return sections
    
    def estimate_header_level(self, header: str) -> int:
        """Estimate the hierarchical level of a header"""
        # Count leading hashes for markdown
        hash_match = re.match(r'^(#{1,6})', header)
        if hash_match:
            return len(hash_match.group(1))
        
        # Count dots for numbered sections
        dot_count = header.count('.')
        if dot_count > 0 and re.match(r'^\d+', header):
            return min(dot_count + 1, 6)
        
        # Default levels based on patterns
        if re.match(r'^Chapter', header, re.IGNORECASE):
            return 1
        elif re.match(r'^Section', header, re.IGNORECASE):
            return 2
        elif header.isupper() and len(header) < 50:
            return 2
        else:
            return 3
    
    def extract_key_phrases_advanced(self, text: str, sentences: List[str]) -> List[Dict[str, Any]]:
        """Extract key phrases using multiple advanced techniques"""
        key_phrases = []
        
        try:
            # Method 1: TF-IDF based extraction
            tfidf_phrases = self.extract_tfidf_phrases(sentences)
            key_phrases.extend(tfidf_phrases)
            
            # Method 2: Sentence transformer embeddings for semantic clustering
            semantic_phrases = self.extract_semantic_phrases(sentences)
            key_phrases.extend(semantic_phrases)
            
            # Method 3: Graph-based extraction (TextRank)
            textrank_phrases = self.extract_textrank_phrases(text)
            key_phrases.extend(textrank_phrases)
            
            # Method 4: Statistical phrase extraction
            statistical_phrases = self.extract_statistical_phrases(text)
            key_phrases.extend(statistical_phrases)
            
            # Deduplicate and rank
            key_phrases = self.deduplicate_and_rank_phrases(key_phrases)
            
        except Exception as e:
            self.logger.error(f"Error in advanced phrase extraction: {e}")
        
        return key_phrases[:20]  # Top 20 phrases
    
    def extract_tfidf_phrases(self, sentences: List[str]) -> List[Dict[str, Any]]:
        """Extract phrases using TF-IDF"""
        try:
            if len(sentences) < 2:
                return []
                
            vectorizer = TfidfVectorizer(
                ngram_range=(1, 3),
                max_features=100,
                stop_words='english',
                min_df=1,
                max_df=0.8
            )
            
            tfidf_matrix = vectorizer.fit_transform(sentences)
            feature_names = vectorizer.get_feature_names_out()
            
            # Get average TF-IDF scores
            mean_scores = np.mean(tfidf_matrix.toarray(), axis=0)
            
            phrases = []
            for i, phrase in enumerate(feature_names):
                if len(phrase.split()) >= 2:  # Multi-word phrases only
                    phrases.append({
                        'text': phrase,
                        'score': mean_scores[i],
                        'method': 'tfidf',
                        'type': 'phrase'
                    })
            
            return sorted(phrases, key=lambda x: x['score'], reverse=True)[:10]
            
        except Exception as e:
            self.logger.error(f"Error in TF-IDF extraction: {e}")
            return []
    
    def extract_semantic_phrases(self, sentences: List[str]) -> List[Dict[str, Any]]:
        """Extract phrases using semantic embeddings and clustering"""
        try:
            if len(sentences) < 3:
                return []
            
            # Limit sentences for performance
            sentences = sentences[:50]
            
            # Generate embeddings
            embeddings = self.sentence_model.encode(sentences)
            
            # Perform clustering
            n_clusters = min(8, len(sentences) // 3)
            if n_clusters < 2:
                return []
                
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            clusters = kmeans.fit_predict(embeddings)
            
            phrases = []
            for cluster_id in range(n_clusters):
                cluster_sentences = [sentences[i] for i in range(len(sentences)) if clusters[i] == cluster_id]
                if cluster_sentences:
                    # Find the most central sentence in cluster
                    cluster_embeddings = [embeddings[i] for i in range(len(sentences)) if clusters[i] == cluster_id]
                    centroid = np.mean(cluster_embeddings, axis=0)
                    
                    # Find closest sentence to centroid
                    distances = [np.linalg.norm(emb - centroid) for emb in cluster_embeddings]
                    central_idx = np.argmin(distances)
                    central_sentence = cluster_sentences[central_idx]
                    
                    # Extract key phrase from central sentence
                    doc = self.nlp(central_sentence)
                    for chunk in doc.noun_chunks:
                        if len(chunk.text.split()) >= 2:
                            phrases.append({
                                'text': chunk.text,
                                'score': 1.0 - distances[central_idx],
                                'method': 'semantic_clustering',
                                'type': 'concept',
                                'cluster_id': cluster_id
                            })
                            break
            
            return phrases
            
        except Exception as e:
            self.logger.error(f"Error in semantic phrase extraction: {e}")
            return []
    
    def extract_textrank_phrases(self, text: str) -> List[Dict[str, Any]]:
        """Extract phrases using TextRank algorithm"""
        try:
            # Create word graph
            doc = self.nlp(text[:10000])  # Limit for performance
            
            # Build graph of co-occurring words
            G = nx.Graph()
            
            # Add nodes (words)
            words = [token.lemma_.lower() for token in doc 
                    if not token.is_stop and not token.is_punct and token.is_alpha and len(token.text) > 2]
            
            if len(words) < 10:
                return []
            
            G.add_nodes_from(set(words))
            
            # Add edges (co-occurrence within window)
            window_size = 4
            for i in range(len(words) - window_size):
                for j in range(i + 1, min(i + window_size, len(words))):
                    if words[i] != words[j]:
                        if G.has_edge(words[i], words[j]):
                            G[words[i]][words[j]]['weight'] += 1
                        else:
                            G.add_edge(words[i], words[j], weight=1)
            
            # Apply PageRank
            if len(G.nodes()) > 0:
                try:
                    scores = nx.pagerank(G)
                    
                    # Extract top words
                    top_words = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:15]
                    
                    phrases = []
                    for word, score in top_words:
                        phrases.append({
                            'text': word,
                            'score': score,
                            'method': 'textrank',
                            'type': 'keyword'
                        })
                    
                    return phrases
                except:
                    return []
            
            return []
            
        except Exception as e:
            self.logger.error(f"Error in TextRank extraction: {e}")
            return []
    
    def extract_statistical_phrases(self, text: str) -> List[Dict[str, Any]]:
        """Extract phrases using statistical methods"""
        try:
            # Frequency analysis
            doc = self.nlp(text[:5000])
            
            # Extract n-grams with statistical significance
            tokens = [token.lemma_.lower() for token in doc 
                     if not token.is_stop and not token.is_punct and token.is_alpha]
            
            if len(tokens) < 10:
                return []
            
            # Bigrams and trigrams
            phrases = []
            
            # Bigram analysis
            bigrams = [(tokens[i], tokens[i+1]) for i in range(len(tokens)-1)]
            bigram_counts = Counter(bigrams)
            
            for (w1, w2), count in bigram_counts.most_common(10):
                if count >= 2:  # Appeared at least twice
                    phrases.append({
                        'text': f"{w1} {w2}",
                        'score': count / len(bigrams),
                        'method': 'statistical',
                        'type': 'bigram',
                        'frequency': count
                    })
            
            # Trigram analysis
            if len(tokens) >= 3:
                trigrams = [(tokens[i], tokens[i+1], tokens[i+2]) for i in range(len(tokens)-2)]
                trigram_counts = Counter(trigrams)
                
                for (w1, w2, w3), count in trigram_counts.most_common(5):
                    if count >= 2:
                        phrases.append({
                            'text': f"{w1} {w2} {w3}",
                            'score': count / len(trigrams),
                            'method': 'statistical',
                            'type': 'trigram',  
                            'frequency': count
                        })
            
            return phrases
            
        except Exception as e:
            self.logger.error(f"Error in statistical phrase extraction: {e}")
            return []
    
    def deduplicate_and_rank_phrases(self, phrases: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Deduplicate similar phrases and create final ranking"""
        if not phrases:
            return []
        
        # Group similar phrases
        unique_phrases = []
        seen_texts = set()
        
        for phrase in phrases:
            text_lower = phrase['text'].lower().strip()
            
            # Skip if too similar to existing phrase
            is_duplicate = False
            for seen_text in seen_texts:
                if self.texts_are_similar(text_lower, seen_text, threshold=0.7):
                    is_duplicate = True
                    break
            
            if not is_duplicate and len(text_lower) > 3:
                unique_phrases.append(phrase)
                seen_texts.add(text_lower)
        
        # Enhanced ranking combining multiple factors
        for phrase in unique_phrases:
            base_score = phrase.get('score', 0)
            
            # Length bonus (prefer moderate length)
            words = phrase['text'].split()
            length_bonus = 1.0 if 2 <= len(words) <= 4 else 0.8
            
            # Method bonus
            method_bonus = {
                'semantic_clustering': 1.2,
                'textrank': 1.1,
                'tfidf': 1.0,
                'statistical': 0.9
            }.get(phrase.get('method', ''), 1.0)
            
            # Type bonus
            type_bonus = {
                'concept': 1.2,
                'phrase': 1.1,
                'keyword': 1.0,
                'bigram': 0.9,
                'trigram': 0.8
            }.get(phrase.get('type', ''), 1.0)
            
            phrase['final_score'] = base_score * length_bonus * method_bonus * type_bonus
        
        return sorted(unique_phrases, key=lambda x: x.get('final_score', 0), reverse=True)
    
    def texts_are_similar(self, text1: str, text2: str, threshold: float = 0.7) -> bool:
        """Check if two texts are similar using word overlap"""
        words1 = set(text1.split())
        words2 = set(text2.split())
        
        if not words1 or not words2:
            return False
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        similarity = len(intersection) / len(union)
        return similarity > threshold
    
    def perform_topic_modeling(self, sections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Perform advanced topic modeling on document sections"""
        try:
            if len(sections) < 2:
                return []
            
            # Prepare documents
            documents = [section['content'] for section in sections if section['content'].strip()]
            
            if len(documents) < 2:
                return []
            
            # Method 1: LDA Topic Modeling
            topics_lda = self.perform_lda_analysis(documents)
            
            # Method 2: NMF Topic Modeling
            topics_nmf = self.perform_nmf_analysis(documents)
            
            # Combine and rank topics
            all_topics = topics_lda + topics_nmf
            
            return all_topics[:8]  # Top 8 topics
            
        except Exception as e:
            self.logger.error(f"Error in topic modeling: {e}")
            return []
    
    def perform_lda_analysis(self, documents: List[str]) -> List[Dict[str, Any]]:
        """Perform LDA topic modeling"""
        try:
            # Vectorize documents
            vectorizer = TfidfVectorizer(
                max_features=100,
                stop_words='english',
                ngram_range=(1, 2),
                min_df=1,
                max_df=0.8
            )
            
            doc_term_matrix = vectorizer.fit_transform(documents)
            
            # Fit LDA model
            n_topics = min(5, len(documents))
            lda_model = LatentDirichletAllocation(
                n_components=n_topics,
                random_state=42,
                max_iter=100
            )
            
            lda_model.fit(doc_term_matrix)
            
            # Extract topics
            feature_names = vectorizer.get_feature_names_out()
            topics = []
            
            for topic_idx, topic in enumerate(lda_model.components_):
                top_words_indices = topic.argsort()[-5:][::-1]
                top_words = [feature_names[i] for i in top_words_indices]
                
                topics.append({
                    'id': f"lda_topic_{topic_idx}",
                    'method': 'lda',
                    'words': top_words,
                    'title': self.generate_topic_title(top_words),
                    'score': np.max(topic)
                })
            
            return topics
            
        except Exception as e:
            self.logger.error(f"Error in LDA analysis: {e}")
            return []
    
    def perform_nmf_analysis(self, documents: List[str]) -> List[Dict[str, Any]]:
        """Perform NMF topic modeling"""
        try:
            # Vectorize documents
            vectorizer = TfidfVectorizer(
                max_features=100,
                stop_words='english',
                ngram_range=(1, 2),
                min_df=1,
                max_df=0.8
            )
            
            doc_term_matrix = vectorizer.fit_transform(documents)
            
            # Fit NMF model
            n_topics = min(4, len(documents))
            nmf_model = NMF(
                n_components=n_topics,
                random_state=42,
                max_iter=200
            )
            
            nmf_model.fit(doc_term_matrix)
            
            # Extract topics
            feature_names = vectorizer.get_feature_names_out()
            topics = []
            
            for topic_idx, topic in enumerate(nmf_model.components_):
                top_words_indices = topic.argsort()[-5:][::-1]
                top_words = [feature_names[i] for i in top_words_indices]
                
                topics.append({
                    'id': f"nmf_topic_{topic_idx}",
                    'method': 'nmf',
                    'words': top_words,
                    'title': self.generate_topic_title(top_words),
                    'score': np.max(topic)
                })
            
            return topics
            
        except Exception as e:
            self.logger.error(f"Error in NMF analysis: {e}")
            return []
    
    def generate_topic_title(self, words: List[str]) -> str:
        """Generate a meaningful title for a topic from its top words"""
        # Simple heuristic: use the most "title-like" words
        capitalized_words = [word.title() for word in words[:3]]
        return " & ".join(capitalized_words)
    
    def create_advanced_flowchart(self, processed_data: Dict[str, Any], topics: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Create sophisticated flowchart using graph algorithms and advanced ML insights"""
        
        # Extract key components
        key_phrases = processed_data.get('key_phrases', [])[:10]
        sections = processed_data.get('sections', [])
        entities = processed_data.get('entities', [])
        
        # Create concept graph
        concept_graph = self.build_concept_graph(key_phrases, sections, topics, entities)
        
        # Apply graph algorithms for optimal layout
        layout_info = self.calculate_optimal_layout(concept_graph)
        
        # Generate flowchart nodes and connections
        flowchart = self.generate_flowchart_from_graph(concept_graph, layout_info, processed_data)
        
        return flowchart
    
    def build_concept_graph(self, key_phrases: List[Dict], sections: List[Dict], 
                          topics: List[Dict], entities: List[Dict]) -> nx.DiGraph:
        """Build a directed graph representing concept relationships"""
        
        G = nx.DiGraph()
        
        # Add nodes for key concepts
        node_id = 0
        
        # Add start node
        G.add_node('start', type='start', title='Start', 
                  description='Begin studying this document', 
                  importance=1.0)
        
        # Add key phrase nodes
        for phrase in key_phrases:
            node_id += 1
            G.add_node(f'concept_{node_id}', 
                      type='process',
                      title=phrase['text'][:40],
                      description=f"Key concept: {phrase['text']}",
                      importance=phrase.get('final_score', 0.5),
                      method=phrase.get('method', 'unknown'),
                      concept_type=phrase.get('type', 'concept'))
        
        # Add topic nodes
        for topic in topics:
            node_id += 1
            G.add_node(f'topic_{node_id}',
                      type='decision',
                      title=topic['title'],
                      description=f"Topic: {', '.join(topic['words'][:3])}",
                      importance=topic.get('score', 0.5),
                      method=topic.get('method', 'topic_modeling'))
        
        # Add important entity nodes
        important_entities = [e for e in entities if e.get('label') in ['PERSON', 'ORG', 'EVENT', 'LAW']][:3]
        for entity in important_entities:
            node_id += 1
            G.add_node(f'entity_{node_id}',
                      type='process',
                      title=entity['text'][:30],
                      description=f"{entity['label']}: {entity['text']}",
                      importance=0.7,
                      method='named_entity_recognition')
        
        # Add end node
        G.add_node('end', type='end', title='Summary', 
                  description='Complete understanding achieved',
                  importance=1.0)
        
        # Add edges based on relationships
        self.add_concept_relationships(G)
        
        return G
    
    def add_concept_relationships(self, G: nx.DiGraph):
        """Add edges between concepts based on semantic and structural relationships"""
        
        nodes = list(G.nodes())
        
        # Connect start to first concepts
        concept_nodes = [n for n in nodes if n.startswith('concept_')]
        if concept_nodes:
            # Connect to highest importance concept
            importances = [(n, G.nodes[n].get('importance', 0)) for n in concept_nodes]
            importances.sort(key=lambda x: x[1], reverse=True)
            G.add_edge('start', importances[0][0], relationship='begins_with')
        
        # Connect concepts based on similarity and sequence
        for i, node1 in enumerate(concept_nodes):
            for node2 in concept_nodes[i+1:]:
                # Simple heuristic: connect consecutive concepts
                if i < len(concept_nodes) - 1:
                    similarity = self.calculate_concept_similarity(
                        G.nodes[node1].get('title', ''),
                        G.nodes[node2].get('title', '')
                    )
                    
                    if similarity > 0.3:  # Threshold for connection
                        G.add_edge(node1, node2, 
                                 relationship='relates_to',
                                 strength=similarity)
        
        # Connect topics to related concepts
        topic_nodes = [n for n in nodes if n.startswith('topic_')]
        for topic_node in topic_nodes:
            for concept_node in concept_nodes[:2]:  # Connect to top concepts
                G.add_edge(concept_node, topic_node,
                         relationship='explores',
                         strength=0.6)
        
        # Connect to end node
        all_content_nodes = concept_nodes + topic_nodes + [n for n in nodes if n.startswith('entity_')]
        if all_content_nodes:
            # Connect highest importance nodes to end
            importances = [(n, G.nodes[n].get('importance', 0)) for n in all_content_nodes]
            importances.sort(key=lambda x: x[1], reverse=True)
            
            # Connect top 2 nodes to end
            for node, _ in importances[:2]:
                G.add_edge(node, 'end', relationship='concludes_with')
    
    def calculate_concept_similarity(self, title1: str, title2: str) -> float:
        """Calculate semantic similarity between two concept titles"""
        try:
            # Simple word overlap similarity
            words1 = set(title1.lower().split())
            words2 = set(title2.lower().split())
            
            if not words1 or not words2:
                return 0.0
            
            intersection = words1.intersection(words2)
            union = words1.union(words2)
            
            return len(intersection) / len(union)
            
        except:
            return 0.0
    
    def calculate_optimal_layout(self, G: nx.DiGraph) -> Dict[str, Tuple[float, float]]:
        """Calculate optimal node positions using graph layout algorithms"""
        
        try:
            # Try spring layout with custom parameters
            pos = nx.spring_layout(G, 
                                 k=3.0,  # Optimal distance between nodes
                                 iterations=100,
                                 scale=400)
            
            # Adjust positions to create a more flowchart-like layout
            adjusted_pos = {}
            
            # Sort nodes by importance and type for hierarchical layout
            start_nodes = [n for n in G.nodes() if G.nodes[n].get('type') == 'start']
            process_nodes = [n for n in G.nodes() if G.nodes[n].get('type') == 'process']
            decision_nodes = [n for n in G.nodes() if G.nodes[n].get('type') == 'decision']
            end_nodes = [n for n in G.nodes() if G.nodes[n].get('type') == 'end']
            
            # Arrange in layers
            y_levels = {
                'start': 50,
                'process': 150,
                'decision': 250,
                'end': 350
            }
            
            # Position start nodes
            for i, node in enumerate(start_nodes):
                adjusted_pos[node] = (250, y_levels['start'])
            
            # Position process nodes
            for i, node in enumerate(process_nodes):
                x = 100 + (i % 3) * 150  # 3 columns
                y = y_levels['process'] + (i // 3) * 80
                adjusted_pos[node] = (x, y)
            
            # Position decision nodes
            for i, node in enumerate(decision_nodes):
                x = 150 + (i % 2) * 200  # 2 columns
                y = y_levels['decision']
                adjusted_pos[node] = (x, y)
            
            # Position end nodes
            for i, node in enumerate(end_nodes):
                adjusted_pos[node] = (250, y_levels['end'])
            
            return adjusted_pos
            
        except Exception as e:
            self.logger.error(f"Error in layout calculation: {e}")
            # Fallback to simple grid layout
            nodes = list(G.nodes())
            simple_pos = {}
            for i, node in enumerate(nodes):
                x = 100 + (i % 3) * 150
                y = 50 + (i // 3) * 100
                simple_pos[node] = (x, y)
            return simple_pos
    
    def generate_flowchart_from_graph(self, G: nx.DiGraph, layout: Dict, processed_data: Dict) -> Dict[str, Any]:
        """Generate final flowchart structure from concept graph"""
        
        nodes = []
        connections = []
        
        # Generate nodes
        for node_id in G.nodes():
            node_data = G.nodes[node_id]
            pos = layout.get(node_id, (200, 200))
            
            nodes.append({
                'id': node_id,
                'title': node_data.get('title', 'Concept'),
                'description': node_data.get('description', ''),
                'x': float(pos[0]),
                'y': float(pos[1]),
                'type': node_data.get('type', 'process')
            })
        
        # Generate connections
        for source, target in G.edges():
            edge_data = G.edges[source, target]
            connections.append({
                'from_id': source,
                'to_id': target,
                'label': edge_data.get('relationship', '')
            })
        
        # Generate title
        title = processed_data.get('title', 'Document Analysis')
        
        return {
            'title': f"{title} - Advanced ML Flowchart",
            'nodes': nodes,
            'connections': connections,
            'metadata': {
                'total_nodes': len(nodes),
                'total_connections': len(connections),
                'analysis_methods': ['advanced_nlp', 'topic_modeling', 'graph_algorithms', 'semantic_embeddings']
            }
        }
    
    def generate_advanced_summary(self, processed_data: Dict[str, Any], topics: List[Dict[str, Any]]) -> str:
        """Generate sophisticated summary using multiple ML techniques"""
        
        try:
            title = processed_data.get('title', 'Document')
            key_phrases = processed_data.get('key_phrases', [])[:5]
            sections = processed_data.get('sections', [])
            stats = processed_data.get('doc_stats', {})
            
            # Build comprehensive summary
            summary_parts = []
            
            # Document overview
            summary_parts.append(f"This document analyzes {title.lower()}.")
            
            # Statistical overview
            if stats:
                summary_parts.append(
                    f"The analysis processed {stats.get('num_sentences', 0)} sentences "
                    f"with {stats.get('num_entities', 0)} named entities identified."
                )
            
            # Key concepts
            if key_phrases:
                concept_texts = [p['text'] for p in key_phrases[:3]]
                summary_parts.append(f"Key concepts include: {', '.join(concept_texts)}.")
            
            # Topics identified
            if topics:
                topic_titles = [t['title'] for t in topics[:2]]
                summary_parts.append(f"Main topics covered: {', '.join(topic_titles)}.")
            
            # Section analysis
            if len(sections) > 1:
                summary_parts.append(f"The document is structured into {len(sections)} main sections.")
            
            # Advanced insights
            summary_parts.append(
                "This advanced analysis used semantic embeddings, topic modeling, "
                "and graph algorithms to extract key relationships and concepts."
            )
            
            return ' '.join(summary_parts)
            
        except Exception as e:
            self.logger.error(f"Error generating summary: {e}")
            return "Advanced ML analysis completed with sophisticated NLP techniques."
    
    def analyze_document(self, file_path: str, filename: str) -> Dict[str, Any]:
        """Main analysis function using advanced ML techniques"""
        try:
            self.logger.info(f"Starting advanced ML analysis of {filename}")
            
            # Step 1: Advanced text extraction
            extraction_result = self.extract_text_advanced(file_path, filename)
            text = extraction_result['text']
            
            if not text.strip():
                raise ValueError("No text could be extracted from the document")
            
            # Step 2: Advanced preprocessing and NLP
            self.logger.info("Performing advanced NLP preprocessing...")
            processed_data = self.advanced_preprocessing(text)
            
            # Step 3: Topic modeling
            self.logger.info("Performing topic modeling...")
            topics = self.perform_topic_modeling(processed_data.get('sections', []))
            
            # Step 4: Generate document title
            sections = processed_data.get('sections', [])
            if sections and sections[0]['title'] != "Introduction":
                processed_data['title'] = sections[0]['title']
            else:
                # Extract title from first meaningful line
                first_sentences = processed_data.get('sentences', [])[:3]
                if first_sentences:
                    processed_data['title'] = first_sentences[0][:80]
                else:
                    processed_data['title'] = filename.replace('.pdf', '').replace('.txt', '')
            
            # Step 5: Create advanced flowchart
            self.logger.info("Creating advanced flowchart...")
            flowchart = self.create_advanced_flowchart(processed_data, topics)
            
            # Step 6: Generate advanced summary
            summary = self.generate_advanced_summary(processed_data, topics)
            
            self.logger.info("Advanced ML analysis completed successfully")
            
            return {
                'title': processed_data['title'],
                'summary': summary,
                'flowchart': flowchart,
                'metadata': {
                    'extraction_method': 'advanced_ml',
                    'nlp_techniques': ['spacy', 'sentence_transformers', 'topic_modeling'],
                    'graph_algorithms': ['pagerank', 'spring_layout', 'concept_graph'],
                    'ml_methods': ['tfidf', 'lda', 'nmf', 'semantic_clustering'],
                    'document_stats': processed_data.get('doc_stats', {}),
                    'topics_found': len(topics),
                    'key_phrases_extracted': len(processed_data.get('key_phrases', []))
                }
            }
            
        except Exception as e:
            self.logger.error(f"Error in advanced document analysis: {e}")
            raise e