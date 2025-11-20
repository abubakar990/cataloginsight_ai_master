
# Workaround for chromadb 0.3.23 compatibility with pydantic v2
try:
    from pydantic_settings import BaseSettings
    import pydantic
    # Monkey patch pydantic to include BaseSettings for old chromadb
    if not hasattr(pydantic, 'BaseSettings'):
        pydantic.BaseSettings = BaseSettings
except ImportError:
    pass

import pandas as pd
import chromadb
from chromadb.config import Settings
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from typing import List, Dict, Tuple
import os


class ProductRAGChatbot:
    def __init__(self, csv_path: str):
        """Initialize the RAG chatbot with CSV data"""
        self.csv_path = csv_path
        self.df = None
        self.client = None
        self.collection = None
        self.embeddings = None
        self.llm = None
        self.llm_available = False
        
        
        self._load_data()
        self._setup_embeddings()
        self._setup_vector_db()
        self._setup_llm()
    
    def _load_data(self):
       
        print("Loading product data from CSV...")
        self.df = pd.read_csv(self.csv_path)
        print(f"Loaded {len(self.df)} products")
        
        self.df['description'] = self.df['description'].fillna('')
        self.df['price'] = pd.to_numeric(self.df['price'], errors='coerce')

        self.id_to_description = {
            str(row['product_id']): row['description']
            for _, row in self.df.iterrows()
        }
        try:
            grp = self.df.groupby('current_category')['price']
            self.category_price_q10 = grp.quantile(0.1).to_dict()
            self.category_price_median = grp.median().to_dict()
            self.category_price_q1 = grp.quantile(0.25).to_dict()
            self.category_price_q3 = grp.quantile(0.75).to_dict()
        except Exception:
            self.category_price_q10 = {}
            self.category_price_median = {}
            self.category_price_q1 = {}
            self.category_price_q3 = {}
        
        import re
        self.category_tokens = {str(cat): set(re.findall(r'[a-zA-Z]+', str(cat).lower()))
                                for cat in self.df['current_category'].dropna().unique()}
        self.category_synonyms = {
            'ac': {'ac', 'air', 'conditioner', 'airconditioner'},
            'television': {'tv', 'television'},
            'refrigerator': {'fridge', 'refrigerator'},
            'smartphone': {'phone', 'smartphone', 'mobile'},
            'laptop': {'laptop', 'notebook'},
            'washing machine': {'washing', 'machine'},
            'microwave': {'microwave', 'oven'},
            'camera': {'camera', 'dslr'},
            'ssd': {'ssd', 'solid', 'state', 'drive'},
            'tablet': {'tablet', 'ipad'}
        }
        
    def _setup_embeddings(self):
        """Setup embedding model for semantic search"""
        print("Setting up embeddings model...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        print("Embeddings model ready")
    
    def _setup_vector_db(self):
        """Setup ChromaDB and create embeddings"""
        print("Setting up vector database...")
        
        # Use Client for chromadb 0.3.x, PersistentClient for 0.5+
        try:
            self.client = chromadb.PersistentClient(
                path="./chroma_db",
                settings=Settings(anonymized_telemetry=False)
            )
        except AttributeError:
            # Fallback for older chromadb versions
            self.client = chromadb.Client(
                settings=Settings(
                    persist_directory="./chroma_db",
                    anonymized_telemetry=False
                )
            )
        
        # Import embedding function for chromadb 0.3.x compatibility
        try:
            from chromadb.utils import embedding_functions
            default_ef = embedding_functions.SentenceTransformerEmbeddingFunction()
        except:
            default_ef = None
        
        self.collection = self.client.get_or_create_collection(
            name="products",
            metadata={"hnsw:space": "cosine"},
            embedding_function=default_ef
        )
        
        # Fix for chromadb 0.3.x: manually set missing attributes if not present
        # This is needed because the Collection object doesn't properly initialize these
        # in chromadb 0.3.23 when used with pydantic v2
        if not hasattr(self.collection, '_client'):
            # Set _client to the client (which is actually a LocalAPI instance)
            object.__setattr__(self.collection, '_client', self.client)
        
        # Set _embedding_function if missing (needed for add/query operations)
        if not hasattr(self.collection, '_embedding_function'):
            # Set to the default embedding function
            if default_ef is not None:
                object.__setattr__(self.collection, '_embedding_function', default_ef)
        
        # Check if collection already has data
        # Handle both old and new chromadb APIs
        count = 0
        try:
            count = self.collection.count()
        except (AttributeError, TypeError, Exception) as e:
            # For old chromadb versions, try using get() to check if data exists
            try:
                result = self.collection.get(limit=1)
                if result and 'ids' in result:
                    count = len(result['ids'])
                else:
                    count = 0
            except:
                # If all else fails, assume empty and proceed
                count = 0
        
        if count > 0:
            print(f"Vector database already initialized with {count} products")
            return
        
        print("Creating product embeddings (this will take a few minutes)...")
        documents = []
        metadatas = []
        ids = []
        
        for idx, row in self.df.iterrows():
            text = f"""Product: {row['product_name']}
Brand: {row['brand_name']}
Seller: {row['seller_name']}
Price: Rs. {row['price']:,.0f}
Category: {row['current_category']}
Description: {row['description']}"""
            
            documents.append(text)
            metadatas.append({
                'product_id': str(row['product_id']),
                'product_name': row['product_name'],
                'brand_name': str(row['brand_name']),
                'seller_name': str(row['seller_name']),
                'price': float(row['price']),
                'category': str(row['current_category'])
            })
            ids.append(f"product_{row['product_id']}")
        
        batch_size = 5000
        for i in range(0, len(documents), batch_size):
            batch_docs = documents[i:i+batch_size]
            batch_metas = metadatas[i:i+batch_size]
            batch_ids = ids[i:i+batch_size]
            
            self.collection.add(
                documents=batch_docs,
                metadatas=batch_metas,
                ids=batch_ids
            )
            print(f"Added batch {i//batch_size + 1}: {len(batch_docs)} products")
        
        print(f"Vector database initialized with {len(documents)} products")
    
    def _setup_llm(self):
        """Setup Ollama LLM for response generation"""
        print("Connecting to Ollama...")
        try:
            self.llm = OllamaLLM(
                model="llama3.2",
                temperature=0.7,
                base_url="http://localhost:11434"  # Default Ollama URL
            )
            print("LLM initialized (will test connection on first use)")
            self.llm_available = True
        except Exception as e:
            print(f"Warning: Could not initialize Ollama: {e}")
            print("The app will work but responses will be simplified (no LLM-generated text)")
            print("To enable LLM responses, please install and start Ollama:")
            print("  1. Download from https://ollama.ai")
            print("  2. Run: ollama serve")
            print("  3. Run: ollama pull llama3.2")
            self.llm = None
            self.llm_available = False
    
    def _understand_query(self, query: str) -> Dict:
        """
        Intelligently parse and understand user query
        Extracts: product_type, price_range, brand, features, sort_order, etc.
        """
        import re
        q_lower = query.lower()
        parsed = {
            'product_type': None,
            'product_keywords': [],
            'excluded_keywords': [],
            'min_price': None,
            'max_price': None,
            'brands': [],
            'features': [],
            'sort_order': None,  # 'cheapest', 'expensive', 'best', None
            'comparison': False,
            'ton_value': None
        }
        
        # Helper function to extract numbers (handles commas and common formats)
        def extract_number(text):
            return float(re.sub(r'[,\s]', '', text))
        
        # Extract price information
        # "under/below/less than/upto X"
        under_patterns = [
            r'(?:under|below|less than|cheaper than|upto|up to|maximum|max)\s+([\d,]+)',
            r'([\d,]+)\s*(?:or less|and below|and under)'
        ]
        for pattern in under_patterns:
            match = re.search(pattern, q_lower)
            if match:
                parsed['max_price'] = extract_number(match.group(1))
                break
        
        # "above/over/more than X"
        over_patterns = [
            r'(?:above|over|more than|minimum|min)\s+([\d,]+)',
            r'([\d,]+)\s*(?:or more|and above|and over)'
        ]
        for pattern in over_patterns:
            match = re.search(pattern, q_lower)
            if match:
                parsed['min_price'] = extract_number(match.group(1))
                break
        
        # "between X and/to Y" or "X to Y"
        range_patterns = [
            r'between\s+([\d,]+)\s+(?:and|to|-)\s+([\d,]+)',
            r'([\d,]+)\s+to\s+([\d,]+)',
            r'([\d,]+)\s*-\s*([\d,]+)'
        ]
        for pattern in range_patterns:
            match = re.search(pattern, q_lower)
            if match:
                num1 = extract_number(match.group(1))
                num2 = extract_number(match.group(2))
                if num1 > 100 and num2 > 100:  # Reasonable price range
                    parsed['min_price'] = min(num1, num2)
                    parsed['max_price'] = max(num1, num2)
                    break
        
        # Extract product type with comprehensive synonyms
        product_mappings = {
            'phone': {
                'keywords': ['phone', 'mobile', 'smartphone', 'cellphone', 'cell phone', 'handset'],
                'exclude': ['gift', 'card', 'voucher', 'coupon', 'case', 'cover', 'charger', 'cable']
            },
            'ac': {
                'keywords': ['ac', 'air conditioner', 'airconditioner', 'air conditioning', 'cooling'],
                'exclude': []
            },
            'tv': {
                'keywords': ['tv', 'television', 'led tv', 'lcd tv', 'oled tv', 'smart tv'],
                'exclude': []
            },
            'laptop': {
                'keywords': ['laptop', 'notebook', 'computer', 'pc'],
                'exclude': ['desktop', 'monitor', 'keyboard', 'mouse']
            },
            'refrigerator': {
                'keywords': ['refrigerator', 'fridge', 'freezer'],
                'exclude': []
            },
            'washing_machine': {
                'keywords': ['washing machine', 'washer', 'laundry'],
                'exclude': []
            },
            'microwave': {
                'keywords': ['microwave', 'oven'],
                'exclude': ['gas oven', 'electric oven']
            },
            'camera': {
                'keywords': ['camera', 'dslr', 'digital camera'],
                'exclude': []
            },
            'tablet': {
                'keywords': ['tablet', 'ipad'],
                'exclude': []
            }
        }
        
        for product_type, mapping in product_mappings.items():
            if any(keyword in q_lower for keyword in mapping['keywords']):
                parsed['product_type'] = product_type
                parsed['product_keywords'] = mapping['keywords']
                parsed['excluded_keywords'] = mapping['exclude']
                break
        
        # Extract brand names (common brands)
        common_brands = [
            'samsung', 'apple', 'xiaomi', 'oppo', 'vivo', 'realme', 'oneplus', 'huawei',
            'dawlance', 'gree', 'haier', 'orient', 'penguin', 'panasonic', 'lg', 'sony',
            'hp', 'dell', 'lenovo', 'asus', 'acer', 'msi',
            'nike', 'adidas', 'puma', 'reebok'
        ]
        for brand in common_brands:
            if brand in q_lower:
                parsed['brands'].append(brand)
        
        # Extract features/specifications
        # Ton value for ACs
        ton_match = re.search(r'(\d+\.?\d*)\s*ton', q_lower)
        if ton_match:
            parsed['ton_value'] = ton_match.group(1)
            parsed['features'].append(f"{ton_match.group(1)} ton")
        
        # Storage for phones/laptops
        storage_match = re.search(r'(\d+)\s*(?:gb|tb)', q_lower)
        if storage_match:
            parsed['features'].append(storage_match.group(0))
        
        # RAM
        ram_match = re.search(r'(\d+)\s*gb\s*(?:ram|memory)', q_lower)
        if ram_match:
            parsed['features'].append(f"{ram_match.group(1)}gb ram")
        
        # Extract sort order
        if any(word in q_lower for word in ['cheapest', 'lowest price', 'affordable', 'budget']):
            parsed['sort_order'] = 'cheapest'
        elif any(word in q_lower for word in ['expensive', 'highest price', 'premium', 'costly']):
            parsed['sort_order'] = 'expensive'
        elif any(word in q_lower for word in ['best', 'top', 'recommended', 'popular']):
            parsed['sort_order'] = 'best'
        
        # Detect comparison queries
        if any(word in q_lower for word in ['compare', 'comparison', 'vs', 'versus', 'difference']):
            parsed['comparison'] = True
        
        return parsed
    
    def search_products(self, query: str, n_results: int = 20) -> Tuple[str, List[Dict]]:
        """
        Search for products using RAG with intelligent query understanding
        Returns: (response_text, list_of_products)
        """
        import re
        
        # Use intelligent query understanding
        query_info = self._understand_query(query)
        
        # Map to old variable names for compatibility
        max_price = query_info['max_price']
        min_price = query_info['min_price']
        required_category_keywords = query_info['product_keywords']
        excluded_keywords = query_info['excluded_keywords']
        required_keywords = query_info['features']
        ton_match = query_info['ton_value'] is not None
        brands = query_info['brands']
        sort_order = query_info['sort_order']
        
        # Add ton value to required keywords if present
        if query_info['ton_value']:
            required_keywords.append(query_info['ton_value'])
        
        q_lower = query.lower()
        category_hints = set()  # Legacy support
        
        # Legacy category hints for backward compatibility
        for _, tokens in getattr(self, 'category_synonyms', {}).items():
            if any(t in q_lower for t in tokens):
                category_hints.update(tokens)
        for cat, tokens in getattr(self, 'category_tokens', {}).items():
            if any(t in q_lower for t in tokens):
                category_hints.update(tokens)
        
        results = self.collection.query(
            query_texts=[query],
            n_results=200 
        )
        
        if not results['documents'][0]:
            return "I couldn't find any products matching your query.", []
        
        products = []
        
        for i, metadata in enumerate(results['metadatas'][0]):
            product = {
                'product_id': metadata['product_id'],
                'product_name': metadata['product_name'],
                'brand_name': metadata['brand_name'],
                'seller_name': metadata['seller_name'],
                'price': metadata['price'],
                'category': metadata['category']
            }
            
            if max_price and product['price'] > max_price:
                continue
            if min_price and product['price'] < min_price:
                continue
            
            require_ton = bool(ton_match)
            desc = self.id_to_description.get(product['product_id'], '')
            product_text = (product['product_name'] + ' ' + desc).lower()
            
            # Exclude products with excluded keywords
            if excluded_keywords:
                if any(excluded in product_text for excluded in excluded_keywords):
                    continue
            
            # Require specific category keywords if detected
            if required_category_keywords:
                if not any(keyword in product_text for keyword in required_category_keywords):
                    continue
            
            if require_ton and ('ton' not in product_text):
                continue
            if required_keywords:
                if not all(keyword in product_text for keyword in required_keywords):
                    continue
            
            # Legacy category hints (less strict, only if no required keywords)
            if category_hints and not required_category_keywords:
                cat_text = product['category'].lower()
                if not any(h in cat_text or h in product_text for h in category_hints):
                    continue

            if product['price'] is None or product['price'] <= 0:
                continue
            
            # Only apply low_thresh filter if user hasn't specified a price range
            # If user specified min_price, respect their choice
            if min_price is None:
                q10 = getattr(self, 'category_price_q10', {}).get(product['category'])
                median = getattr(self, 'category_price_median', {}).get(product['category'])
                q1 = getattr(self, 'category_price_q1', {}).get(product['category'])
                q3 = getattr(self, 'category_price_q3', {}).get(product['category'])
                if q10 or median or (q1 is not None and q3 is not None):
                    low_thresh = 1000
                    if q10:
                        low_thresh = max(low_thresh, 0.5 * q10)
                    if median:
                        low_thresh = max(low_thresh, 0.3 * median)
                    if (q1 is not None and q3 is not None and q3 > q1):
                        iqr = q3 - q1
                        low_thresh = max(low_thresh, q1 - 1.5 * iqr)
                
                if 'ton' in q_lower:
                    try:
                        df_cat = self.df[self.df['current_category'].astype(str) == str(product['category'])]
                        mask_ton = df_cat['product_name'].str.lower().str.contains('ton') | df_cat['description'].str.lower().str.contains('ton')
                        med_attr = float(df_cat.loc[mask_ton, 'price'].median()) if not df_cat.loc[mask_ton, 'price'].median() != df_cat.loc[mask_ton, 'price'].median() else None
                    except Exception:
                        med_attr = None
                    if med_attr:
                        low_thresh = max(low_thresh, 0.5 * med_attr)
                
                if product['price'] < low_thresh:
                    continue
            
            products.append(product)
            
            if len(products) >= n_results:
                break
        
        if not products:
            relaxed = []
            for metadata in results['metadatas'][0]:
                product = {
                    'product_id': metadata['product_id'],
                    'product_name': metadata['product_name'],
                    'brand_name': metadata['brand_name'],
                    'seller_name': metadata['seller_name'],
                    'price': metadata['price'],
                    'category': metadata['category']
                }
                if max_price is not None and product['price'] > max_price:
                    continue
                if min_price is not None and product['price'] < min_price:
                    continue
                if product['price'] is None or product['price'] <= 0:
                    continue
                
                desc = self.id_to_description.get(product['product_id'], '')
                product_text = (product['product_name'] + ' ' + desc).lower()
                brand_text = str(product['brand_name']).lower()
                
                # Exclude products with excluded keywords
                if excluded_keywords:
                    if any(excluded in product_text for excluded in excluded_keywords):
                        continue
                
                # Require specific category keywords if detected
                if required_category_keywords:
                    if not any(keyword in product_text for keyword in required_category_keywords):
                        continue
                
                # Filter by brand if specified
                if brands:
                    if not any(brand in brand_text for brand in brands):
                        continue
                
                # Legacy category hints (less strict, only if no required keywords)
                if category_hints and not required_category_keywords:
                    cat_text = product['category'].lower()
                    if not any(h in cat_text or h in product_text for h in category_hints):
                        continue
                
                # Only apply low_thresh filter if user hasn't specified a price range
                if min_price is None:
                    q10 = getattr(self, 'category_price_q10', {}).get(product['category'])
                    median = getattr(self, 'category_price_median', {}).get(product['category'])
                    q1 = getattr(self, 'category_price_q1', {}).get(product['category'])
                    q3 = getattr(self, 'category_price_q3', {}).get(product['category'])
                    low_thresh = 1000
                    if q10:
                        low_thresh = max(low_thresh, 0.5 * q10)
                    if median:
                        low_thresh = max(low_thresh, 0.3 * median)
                    if (q1 is not None and q3 is not None and q3 > q1):
                        iqr = q3 - q1
                        low_thresh = max(low_thresh, q1 - 1.5 * iqr)
                    if 'ton' in q_lower:
                        try:
                            df_cat = self.df[self.df['current_category'].astype(str) == str(product['category'])]
                            mask_ton = df_cat['product_name'].str.lower().str.contains('ton') | df_cat['description'].str.lower().str.contains('ton')
                            med_attr = float(df_cat.loc[mask_ton, 'price'].median()) if not df_cat.loc[mask_ton, 'price'].median() != df_cat.loc[mask_ton, 'price'].median() else None
                        except Exception:
                            med_attr = None
                        if med_attr:
                            low_thresh = max(low_thresh, 0.5 * med_attr)
                    if product['price'] < low_thresh:
                        continue
                
                relaxed.append(product)
                if len(relaxed) >= n_results:
                    break
            if relaxed:
                products = relaxed
            else:
                return "I couldn't find any products matching your criteria.", []

        # Sort products based on query intent
        if sort_order == 'cheapest':
            products.sort(key=lambda x: x['price'])
        elif sort_order == 'expensive':
            products.sort(key=lambda x: x['price'], reverse=True)
        elif sort_order == 'best':
            # For "best", we could use rating if available, or keep original order
            # For now, keep original semantic search order
            pass
        
        context_text = "Available products:\n\n"
        for i, product in enumerate(products):
            context_text += f"{i+1}. {product['product_name']}\n"
            context_text += f"   Brand: {product['brand_name']}\n"
            context_text += f"   Price: Rs. {product['price']:,.0f}\n"
            context_text += f"   Seller: {product['seller_name']}\n\n"
        
        # Generate response using LLM if available, otherwise use simple fallback
        if self.llm_available and self.llm is not None:
            try:
                prompt = f"""You are a helpful shopping assistant for a Pakistani e-commerce platform.

User Query: {query}

{context_text}

Provide a brief, helpful response (2-3 sentences max). Only list products from "Available products" above with their prices. Do not invent items not in the list.
Be concise and direct. Don't add extra conversation.

Response:"""
                
                response = self.llm.invoke(prompt)
            except Exception as e:
                # If LLM fails during query (connection error, etc.), fall back to simple response
                # Also mark LLM as unavailable for future queries
                self.llm_available = False
                if len(products) > 0:
                    response = f"I found {len(products)} product(s) matching your query: '{query}'. Here are the results:"
                else:
                    response = f"I couldn't find any products matching your query: '{query}'. Please try different search terms."
        else:
            # Simple fallback response when Ollama is not available
            if len(products) > 0:
                response = f"I found {len(products)} product(s) matching your query: '{query}'. Here are the results:"
            else:
                response = f"I couldn't find any products matching your query: '{query}'. Please try different search terms."
        
        return response, products
    
    def query(self, user_query: str) -> Tuple[str, List[Dict]]:
        """
        Main query method - returns response text and product list
        This is what the web app will call
        """
        return self.search_products(user_query)


def main():
    """Test the chatbot with sample queries"""
    print("=" * 60)
    print("RAG Product Chatbot - Testing")
    print("=" * 60)
    
    chatbot = ProductRAGChatbot("products_dataset_20251012_030845.csv")
    
    print("\n" + "=" * 60)
    print("Chatbot Ready! Testing with sample queries...")
    print("=" * 60)
    
    # Test queries
    test_queries = [
        "Find me air conditioners under 150000",
        "Show me Dawlance products",
        "What are the cheapest 1.5 ton ACs?"
    ]
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        print("-" * 60)
        response, products = chatbot.query(query)
        print(f"\nResponse:\n{response}")
        print(f"\nFound {len(products)} products")
        print("-" * 60)


if __name__ == "__main__":
    main()
