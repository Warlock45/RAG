import os
import uuid
from pathlib import Path
from typing import Dict, List
import pdfplumber
from pypdf import PdfReader
import PyPDF2
from io import BytesIO
import re
from app.ingestion.chunking import chunk_text

class PDFContentExtractor:
    """Extract text from PDFs using robust methods"""
    
    def __init__(self, pdf_path: str):
        self.pdf_path = pdf_path
        self.pages_content = []
    
    def extract_all(self) -> Dict:
        """Extract all content from PDF"""
        print(f"📄 Processing: {Path(self.pdf_path).name}")
        
        # Try multiple extraction methods
        methods = [
            self._extract_with_pypdf,
            self._extract_with_pdfplumber,
            self._extract_with_pypdf2,
            self._extract_binary_fallback
        ]
        
        for method in methods:
            try:
                print(f"   Trying {method.__name__}...")
                result = method()
                if result and len(result['pages']) > 0 and any(p['text'].strip() for p in result['pages']):
                    self.pages_content = result['pages']
                    print(f"   ✅ Success with {method.__name__}")
                    break
            except Exception as e:
                print(f"   ❌ {method.__name__} failed: {str(e)[:50]}")
                continue
        
        if not self.pages_content or not any(p['text'].strip() for p in self.pages_content):
            print(f"   ⚠️ All extraction methods failed or produced no content")
            # Create a minimal document to indicate the file exists
            self.pages_content = [{
                'page_number': 1,
                'text': f"[PDF file: {Path(self.pdf_path).name} - Could not extract text content]",
                'tables': []
            }]
        
        print(f"✅ Processed {len(self.pages_content)} pages")
        return self._compile_results()
    
    def _extract_with_pypdf(self) -> Dict:
        """Extract using pypdf (most reliable)"""
        try:
            with open(self.pdf_path, 'rb') as file:
                # Read file to check if it's valid
                header = file.read(5)
                file.seek(0)
                
                if header[:4] != b'%PDF':
                    raise ValueError("Not a valid PDF file")
                
                reader = PdfReader(file)
                pages = []
                
                for page_num in range(len(reader.pages)):
                    page_data = {
                        'page_number': page_num + 1,
                        'text': '',
                        'tables': []
                    }
                    
                    try:
                        page = reader.pages[page_num]
                        text = page.extract_text()
                        if text:
                            # Clean up the text
                            text = self._clean_text(text)
                            page_data['text'] = text
                    except Exception as e:
                        print(f"      Page {page_num + 1} error: {e}")
                        continue
                    
                    pages.append(page_data)
                
                return {'pages': pages}
        except Exception as e:
            raise Exception(f"PyPDF failed: {e}")
    
    def _extract_with_pdfplumber(self) -> Dict:
        """Extract using pdfplumber"""
        try:
            with pdfplumber.open(self.pdf_path) as pdf:
                pages = []
                
                for page_num, page in enumerate(pdf.pages, 1):
                    page_data = {
                        'page_number': page_num,
                        'text': '',
                        'tables': []
                    }
                    
                    try:
                        text = page.extract_text()
                        if text:
                            text = self._clean_text(text)
                            page_data['text'] = text
                    except:
                        pass
                    
                    pages.append(page_data)
                
                return {'pages': pages}
        except Exception as e:
            raise Exception(f"pdfplumber failed: {e}")
    
    def _extract_with_pypdf2(self) -> Dict:
        """Extract using PyPDF2 (legacy)"""
        try:
            with open(self.pdf_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                pages = []
                
                for page_num in range(len(reader.pages)):
                    page_data = {
                        'page_number': page_num + 1,
                        'text': '',
                        'tables': []
                    }
                    
                    try:
                        page = reader.pages[page_num]
                        text = page.extract_text()
                        if text:
                            text = self._clean_text(text)
                            page_data['text'] = text
                    except:
                        pass
                    
                    pages.append(page_data)
                
                return {'pages': pages}
        except Exception as e:
            raise Exception(f"PyPDF2 failed: {e}")
    
    def _extract_binary_fallback(self) -> Dict:
        """Extract text using binary reading as last resort"""
        try:
            with open(self.pdf_path, 'rb') as file:
                content = file.read()
                
                # Try to extract any ASCII text
                text_chunks = []
                current_chunk = []
                
                for byte in content:
                    if 32 <= byte <= 126:  # Printable ASCII
                        current_chunk.append(chr(byte))
                    elif current_chunk:
                        chunk = ''.join(current_chunk)
                        # Only keep chunks that look like real text
                        if len(chunk) > 20 and ' ' in chunk:
                            text_chunks.append(chunk)
                        current_chunk = []
                
                if current_chunk:
                    chunk = ''.join(current_chunk)
                    if len(chunk) > 20 and ' ' in chunk:
                        text_chunks.append(chunk)
                
                if text_chunks:
                    full_text = ' '.join(text_chunks)
                    full_text = self._clean_text(full_text)
                    return {
                        'pages': [{
                            'page_number': 1,
                            'text': full_text[:10000],  # Limit size
                            'tables': []
                        }]
                    }
                else:
                    raise Exception("No readable text found")
        except Exception as e:
            raise Exception(f"Binary extraction failed: {e}")
    
    def _clean_text(self, text: str) -> str:
        """Clean extracted text"""
        if not text:
            return ""
        
        # Remove excessive whitespace
        text = ' '.join(text.split())
        
        # Remove common PDF artifacts
        text = re.sub(r'\s+', ' ', text)  # Multiple spaces to single
        text = re.sub(r'\n+', '\n', text)  # Multiple newlines to single
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)  # Remove control chars
        
        return text.strip()
    
    def _compile_results(self) -> Dict:
        return {
            'pages': self.pages_content,
            'total_pages': len(self.pages_content)
        }
    


    def create_documents(self, chunk_size=1000, overlap=200):
        documents = []

        for page_data in self.pages_content:

            page_num = page_data['page_number']
            page_text = page_data.get('text', '')

            if not page_text or not page_text.strip():
                continue

            chunks = chunk_text(page_text, chunk_size, overlap)

            for chunk_num, chunk in enumerate(chunks, 1):
                id=f"doc_{uuid.uuid4().hex}"
                documents.append({
                    'id':id,
                    'content': chunk,
                    'metadata': {
                        'source': self.pdf_path,
                        'page': page_num,
                        'chunk': chunk_num
                    }
                })

        return documents


class TextProcessor:
    """Process text files"""
    
    @staticmethod
    def process_text_file(
        file_path: str,
        chunk_size: int = 1000,
        overlap: int = 200
    ) -> List[Dict]:

        try:
            encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
            content = None

            for encoding in encodings:
                try:
                    with open(file_path, 'r', encoding=encoding,
                            errors='ignore') as f:
                        content = f.read()
                    break
                except Exception:
                    continue

            if content is None:
                with open(file_path, 'rb') as f:
                    content = f.read().decode('ascii', errors='ignore')

        except Exception as e:
            print(f"Error reading file {file_path}: {e}")
            return []

        if not content or not content.strip():
            return []

        content = ' '.join(content.split())

        chunks = chunk_text(content, chunk_size, overlap)

        documents = []

        for i, chunk in enumerate(chunks):
            id=f"doc_{uuid.uuid4().hex}"
            documents.append({
                'id':id,
                'content': chunk,
                'metadata': {
                    'source': file_path,
                    'page': i + 1,
                    'chunk': i + 1
                }
            })

        return documents
    

    @staticmethod
    def process_text_content(
        text: str,
        source_name: str = "user_input",
        chunk_size: int = 1000,
        overlap: int = 200
    ) -> List[Dict]:
        """Process raw text content into chunks."""

        if not text or not text.strip():
            return []

        # Preserve paragraph boundaries while cleaning whitespace
        paragraphs = [
            p.strip()
            for p in re.split(r'\n\s*\n', text)
            if p.strip()
        ]

        documents = []

        for page_num, paragraph in enumerate(paragraphs, start=1):

            # Normalize whitespace within each paragraph
            paragraph = ' '.join(paragraph.split())

            # Divide each paragraph into chunks
            chunks = chunk_text(
                paragraph,
                chunk_size=chunk_size,
                overlap=overlap
            )

            for chunk_num, chunk in enumerate(chunks, start=1):
                id=f"doc_{uuid.uuid4().hex}"
                documents.append({
                    'id':id,
                    'content': chunk,
                    'metadata': {
                        'source': source_name,
                        'page': page_num,
                        'chunk': chunk_num
                    }
                })

        return documents


