"""
Dataset Downloader Module
Automatically downloads Wikipedia articles for the knowledge base
"""

import os
import wikipedia
from typing import List, Dict


class DatasetDownloader:
    """Downloads and prepares dataset from Wikipedia"""
    
    def __init__(self, data_path: str = "data/documents"):
        self.data_path = data_path
        self.topics = [
            "Artificial Intelligence",
            "Machine Learning",
            "Neural Network",
            "Cybersecurity",
            "Python (programming language)",
            "Data Science",
            "Deep Learning"
        ]
    
    def check_documents_exist(self) -> bool:
        """Check if documents folder has any files"""
        if not os.path.exists(self.data_path):
            return False
        
        files = [f for f in os.listdir(self.data_path) 
                if f.endswith(('.txt', '.pdf'))]
        return len(files) > 0
    
    def download_wikipedia_article(self, topic: str) -> Dict[str, str]:
        """
        Download a single Wikipedia article
        Returns dict with status and message
        """
        try:
            # Set language to English
            wikipedia.set_lang("en")
            
            # Get page content
            page = wikipedia.page(topic, auto_suggest=True)
            content = page.content
            
            # Create filename
            filename = topic.replace(" ", "_").replace("(", "").replace(")", "") + ".txt"
            filepath = os.path.join(self.data_path, filename)
            
            # Write content to file
            with open(filepath, "w", encoding="utf-8") as f:
                # Add title and summary
                f.write(f"Title: {page.title}\n")
                f.write(f"URL: {page.url}\n")
                f.write(f"\n{'='*80}\n\n")
                f.write(content)
            
            return {
                "status": "success",
                "topic": topic,
                "filename": filename,
                "size": len(content)
            }
        
        except wikipedia.exceptions.DisambiguationError as e:
            # Handle disambiguation - try first option
            try:
                page = wikipedia.page(e.options[0])
                content = page.content
                filename = topic.replace(" ", "_").replace("(", "").replace(")", "") + ".txt"
                filepath = os.path.join(self.data_path, filename)
                
                with open(filepath, "w", encoding="utf-8") as f:
                    f.write(f"Title: {page.title}\n")
                    f.write(f"URL: {page.url}\n")
                    f.write(f"\n{'='*80}\n\n")
                    f.write(content)
                
                return {
                    "status": "success",
                    "topic": topic,
                    "filename": filename,
                    "size": len(content),
                    "note": f"Used disambiguation: {e.options[0]}"
                }
            except Exception as inner_e:
                return {
                    "status": "error",
                    "topic": topic,
                    "error": f"Disambiguation error: {str(inner_e)}"
                }
        
        except wikipedia.exceptions.PageError:
            return {
                "status": "error",
                "topic": topic,
                "error": "Page not found"
            }
        
        except Exception as e:
            return {
                "status": "error",
                "topic": topic,
                "error": str(e)
            }
    
    def download_all_articles(self) -> List[Dict[str, str]]:
        """Download all Wikipedia articles"""
        # Create directory if it doesn't exist
        os.makedirs(self.data_path, exist_ok=True)
        
        print("=" * 80)
        print("DOWNLOADING WIKIPEDIA ARTICLES")
        print("=" * 80)
        
        results = []
        
        for i, topic in enumerate(self.topics, 1):
            print(f"\n[{i}/{len(self.topics)}] Downloading: {topic}")
            result = self.download_wikipedia_article(topic)
            results.append(result)
            
            if result["status"] == "success":
                size_kb = result["size"] / 1024
                print(f"✅ Success: {result['filename']} ({size_kb:.1f} KB)")
                if "note" in result:
                    print(f"   Note: {result['note']}")
            else:
                print(f"❌ Failed: {result['error']}")
        
        # Summary
        successful = sum(1 for r in results if r["status"] == "success")
        failed = len(results) - successful
        
        print("\n" + "=" * 80)
        print("DOWNLOAD SUMMARY")
        print("=" * 80)
        print(f"Total topics: {len(self.topics)}")
        print(f"Successful: {successful}")
        print(f"Failed: {failed}")
        print(f"Documents saved to: {self.data_path}")
        print("=" * 80)
        
        return results
    
    def prepare_dataset(self) -> bool:
        """
        Main method to prepare dataset
        Downloads articles if documents folder is empty
        Returns True if documents are ready
        """
        if self.check_documents_exist():
            print(f"✅ Documents already exist in {self.data_path}")
            files = [f for f in os.listdir(self.data_path) 
                    if f.endswith(('.txt', '.pdf'))]
            print(f"   Found {len(files)} document(s)")
            return True
        
        print(f"📥 No documents found in {self.data_path}")
        print("   Starting automatic download from Wikipedia...")
        
        results = self.download_all_articles()
        
        # Check if at least some downloads were successful
        successful = sum(1 for r in results if r["status"] == "success")
        
        if successful > 0:
            print(f"\n✅ Dataset preparation complete!")
            print(f"   {successful} articles downloaded successfully")
            return True
        else:
            print(f"\n❌ Dataset preparation failed!")
            print("   No articles were downloaded successfully")
            return False


def main():
    """Standalone script to download dataset"""
    downloader = DatasetDownloader()
    success = downloader.prepare_dataset()
    
    if not success:
        print("\n⚠️  Warning: Dataset preparation failed")
        print("   Please check your internet connection and try again")
        exit(1)


if __name__ == "__main__":
    main()
