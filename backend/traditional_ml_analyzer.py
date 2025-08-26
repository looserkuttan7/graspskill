"""
Traditional ML-based PDF analyzer without LLMs
Uses spaCy, NLTK, and scikit-learn for intelligent PDF-to-flowchart conversion
"""

import spacy
import nltk
import pdfplumber
import re
import networkx as nx
from collections import defaultdict, Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from typing import List, Dict, Tuple, Any
import logging
import string

class TraditionalMLAnalyzer:
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.setup_nlp_models()
        
    def setup_nlp_models(self):
        """Initialize NLP models and download required data"""
        try:
            # Load spaCy model (download if not exists)
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            self.logger.warning("Downloading spaCy model...")
            spacy.cli.download("en_core_web_sm")
            self.nlp = spacy.load("en_core_web_sm")
        
        # Download NLTK data
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')
            
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords')
            
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from PDF using pdfplumber"""
        try:
            text = ""
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            return text
        except Exception as e:
            self.logger.error(f"Error extracting PDF text: {e}")
            return ""
    
    def extract_text_from_txt(self, txt_path: str) -> str:
        """Extract text from TXT file"""
        try:
            with open(txt_path, 'r', encoding='utf-8') as file:
                return file.read()
        except Exception as e:
            self.logger.error(f"Error reading TXT file: {e}")
            return ""
    
    def preprocess_text(self, text: str) -> Dict[str, Any]:
        """Preprocess text and extract key information"""
        # Clean text
        text = re.sub(r'\s+', ' ', text)  # Multiple spaces to single
        text = re.sub(r'\n+', '\n', text)  # Multiple newlines to single
        
        # Split into sentences
        sentences = nltk.sent_tokenize(text)
        
        # Process with spaCy
        doc = self.nlp(text)
        
        # Extract key information
        result = {
            'original_text': text,
            'sentences': sentences,
            'doc': doc,
            'entities': [(ent.text, ent.label_) for ent in doc.ents],
            'noun_phrases': [chunk.text for chunk in doc.noun_chunks],
            'title': self.extract_title(text),
            'sections': self.extract_sections(text)
        }
        
        return result
    
    def extract_title(self, text: str) -> str:
        """Extract document title from text"""
        lines = text.split('\n')
        for line in lines[:10]:  # Check first 10 lines
            line = line.strip()
            if len(line) > 5 and len(line) < 100:  # Reasonable title length
                # Check if it looks like a title (no punctuation at end, title case)
                if not line.endswith('.') and any(word[0].isupper() for word in line.split()):
                    return line
        
        # Fallback: use first non-empty line
        for line in lines:
            line = line.strip()
            if line:
                return line[:80] + ("..." if len(line) > 80 else "")
        
        return "Document Analysis"
    
    def extract_sections(self, text: str) -> List[Dict[str, str]]:
        """Extract sections/chapters from text"""
        sections = []
        lines = text.split('\n')
        current_section = None
        current_content = []
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            # Check if line looks like a section header
            if self.is_section_header(line):
                # Save previous section
                if current_section:
                    sections.append({
                        'title': current_section,
                        'content': ' '.join(current_content)
                    })
                
                # Start new section
                current_section = line
                current_content = []
            else:
                current_content.append(line)
        
        # Add final section
        if current_section:
            sections.append({
                'title': current_section,
                'content': ' '.join(current_content)
            })
        
        return sections
    
    def is_section_header(self, line: str) -> bool:
        """Determine if a line is a section header"""
        # Check for chapter/section patterns
        patterns = [
            r'^Chapter\s+\d+',
            r'^Section\s+\d+',
            r'^\d+\.\s+[A-Z]',
            r'^[A-Z][a-z\s]+:$',
            r'^[A-Z][A-Z\s]+$'  # ALL CAPS
        ]
        
        return any(re.match(pattern, line, re.IGNORECASE) for pattern in patterns)
    
    def extract_key_concepts(self, processed_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract key concepts using NLP techniques"""
        doc = processed_data['doc']
        sentences = processed_data['sentences']
        
        concepts = []
        
        # Method 1: Important noun phrases
        for chunk in doc.noun_chunks:
            if len(chunk.text.split()) <= 4 and len(chunk.text) > 3:
                concepts.append({
                    'text': chunk.text,
                    'type': 'concept',
                    'importance': self.calculate_importance(chunk.text, processed_data),
                    'sentence': self.find_sentence_for_concept(chunk.text, sentences)
                })
        
        # Method 2: Named entities
        for ent in doc.ents:
            if ent.label_ in ['PERSON', 'ORG', 'EVENT', 'LAW', 'LANGUAGE']:
                concepts.append({
                    'text': ent.text,
                    'type': 'entity',
                    'importance': self.calculate_importance(ent.text, processed_data),
                    'sentence': self.find_sentence_for_concept(ent.text, sentences)
                })
        
        # Method 3: Process-like sentences
        for sent in sentences:
            if self.is_process_sentence(sent):
                concepts.append({
                    'text': self.extract_process_summary(sent),
                    'type': 'process',
                    'importance': 0.7,
                    'sentence': sent
                })
        
        # Remove duplicates and sort by importance
        concepts = self.deduplicate_concepts(concepts)
        concepts.sort(key=lambda x: x['importance'], reverse=True)
        
        return concepts[:12]  # Limit to top 12 concepts
    
    def calculate_importance(self, concept: str, processed_data: Dict[str, Any]) -> float:
        """Calculate importance score for a concept"""
        text = processed_data['original_text'].lower()
        concept_lower = concept.lower()
        
        # Frequency score
        frequency = text.count(concept_lower)
        freq_score = min(frequency / 10.0, 1.0)
        
        # Length score (moderate length preferred)
        len_score = 1.0 - abs(len(concept.split()) - 2) * 0.2
        len_score = max(len_score, 0.1)
        
        # Position score (earlier concepts are more important)
        position = text.find(concept_lower)
        pos_score = 1.0 - (position / len(text)) * 0.3 if position != -1 else 0.5
        
        return (freq_score * 0.4 + len_score * 0.3 + pos_score * 0.3)
    
    def is_process_sentence(self, sentence: str) -> bool:
        """Check if sentence describes a process or action"""
        process_indicators = [
            'first', 'then', 'next', 'finally', 'step', 'process',
            'method', 'procedure', 'algorithm', 'technique'
        ]
        
        sentence_lower = sentence.lower()
        return any(indicator in sentence_lower for indicator in process_indicators)
    
    def extract_process_summary(self, sentence: str) -> str:
        """Extract a short summary from a process sentence"""
        words = sentence.split()
        if len(words) <= 8:
            return sentence
        
        # Try to find the main action
        doc = self.nlp(sentence)
        for token in doc:
            if token.pos_ == 'VERB' and not token.is_stop:
                # Find noun phrase around this verb
                start = max(0, token.i - 3)
                end = min(len(doc), token.i + 4)
                return doc[start:end].text
        
        # Fallback: take first 8 words
        return ' '.join(words[:8]) + "..."
    
    def deduplicate_concepts(self, concepts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Remove duplicate or very similar concepts"""
        unique_concepts = []
        seen_texts = set()
        
        for concept in concepts:
            text_lower = concept['text'].lower().strip()
            
            # Skip if too similar to existing concept
            is_duplicate = False
            for seen_text in seen_texts:
                if self.texts_are_similar(text_lower, seen_text):
                    is_duplicate = True
                    break
            
            if not is_duplicate and len(text_lower) > 2:
                unique_concepts.append(concept)
                seen_texts.add(text_lower)
        
        return unique_concepts
    
    def texts_are_similar(self, text1: str, text2: str, threshold: float = 0.8) -> bool:
        """Check if two texts are similar"""
        # Simple similarity check
        words1 = set(text1.split())
        words2 = set(text2.split())
        
        if not words1 or not words2:
            return False
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        similarity = len(intersection) / len(union)
        return similarity > threshold
    
    def find_sentence_for_concept(self, concept: str, sentences: List[str]) -> str:
        """Find the sentence containing the concept"""
        concept_lower = concept.lower()
        for sentence in sentences:
            if concept_lower in sentence.lower():
                return sentence
        return ""
    
    def create_flowchart_structure(self, concepts: List[Dict[str, Any]], processed_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create flowchart structure from concepts"""
        nodes = []
        connections = []
        
        # Create start node
        nodes.append({
            'id': 'start',
            'title': 'Start',
            'description': f"Begin studying: {processed_data.get('title', 'Document')}",
            'x': 250.0,
            'y': 50.0,
            'type': 'start'
        })
        
        # Convert concepts to nodes
        y_position = 150.0
        x_positions = [100.0, 250.0, 400.0]  # Three column layout
        col_index = 0
        
        for i, concept in enumerate(concepts):
            node_type = self.determine_node_type(concept, i, len(concepts))
            
            nodes.append({
                'id': f'node_{i}',
                'title': concept['text'][:40],
                'description': concept['sentence'][:100] + "..." if len(concept['sentence']) > 100 else concept['sentence'],
                'x': x_positions[col_index],
                'y': y_position,
                'type': node_type
            })
            
            # Create connection from previous node
            if i == 0:
                connections.append({
                    'from_id': 'start',
                    'to_id': f'node_{i}',
                    'label': ''
                })
            else:
                connections.append({
                    'from_id': f'node_{i-1}',
                    'to_id': f'node_{i}',
                    'label': ''
                })
            
            # Update position
            col_index = (col_index + 1) % 3
            if col_index == 0:
                y_position += 100.0
        
        # Create end node
        if concepts:
            end_y = y_position + 50.0
            nodes.append({
                'id': 'end',
                'title': 'Summary',
                'description': 'Complete understanding of the key concepts and their relationships.',
                'x': 250.0,
                'y': end_y,
                'type': 'end'
            })
            
            # Connect last concept to end
            connections.append({
                'from_id': f'node_{len(concepts)-1}',
                'to_id': 'end',
                'label': ''
            })
        
        return {
            'title': f"{processed_data.get('title', 'Document')} - Study Flowchart",
            'nodes': nodes,
            'connections': connections
        }
    
    def determine_node_type(self, concept: Dict[str, Any], index: int, total: int) -> str:
        """Determine the type of node based on concept characteristics"""
        concept_text = concept['text'].lower()
        concept_type = concept.get('type', 'concept')
        
        # Decision indicators
        if any(word in concept_text for word in ['choice', 'decision', 'if', 'whether', 'option']):
            return 'decision'
        
        # Process indicators
        if concept_type == 'process' or any(word in concept_text for word in ['method', 'process', 'step', 'procedure']):
            return 'process'
        
        # Most concepts are processes by default
        return 'process'
    
    def generate_summary(self, processed_data: Dict[str, Any], concepts: List[Dict[str, Any]]) -> str:
        """Generate a summary of the document"""
        title = processed_data.get('title', 'Document')
        key_concepts = [c['text'] for c in concepts[:5]]
        
        summary = f"This document covers {title.lower()}. "
        if key_concepts:
            summary += f"Key topics include: {', '.join(key_concepts[:3])}. "
        
        summary += f"The analysis identified {len(concepts)} main concepts for study."
        
        return summary
    
    def analyze_document(self, file_path: str, filename: str) -> Dict[str, Any]:
        """Main analysis function - processes document and returns flowchart data"""
        try:
            # Extract text based on file type
            if filename.lower().endswith('.pdf'):
                text = self.extract_text_from_pdf(file_path)
            else:
                text = self.extract_text_from_txt(file_path)
            
            if not text.strip():
                raise ValueError("No text could be extracted from the document")
            
            # Process the text
            processed_data = self.preprocess_text(text)
            
            # Extract key concepts
            concepts = self.extract_key_concepts(processed_data)
            
            # Create flowchart structure
            flowchart = self.create_flowchart_structure(concepts, processed_data)
            
            # Generate summary
            summary = self.generate_summary(processed_data, concepts)
            
            return {
                'title': processed_data['title'],
                'summary': summary,
                'flowchart': flowchart
            }
            
        except Exception as e:
            self.logger.error(f"Error analyzing document: {e}")
            raise e