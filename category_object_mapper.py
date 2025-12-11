"""
Category-specific object detection mappings generator.
Uses LLM to define and maintain relevant objects per category.
"""
import os
import json
from typing import Dict, List, Any
import openai
from openai import OpenAI

# Base prompt for generating category-specific objects
CATEGORY_OBJECTS_PROMPT = """
For the following advertising category, list objects, items, or visual elements that would strongly indicate this category in a video advertisement.

Category: {category}

Consider:
1. Products typically shown in these ads
2. Related items and accessories
3. Settings and environments
4. People and their activities
5. Branding elements

Format your response as a JSON object with these keys:
- primary_objects: Objects that are very strongly associated with this category
- secondary_objects: Supporting objects that commonly appear
- setting_objects: Background/environmental objects
- action_indicators: Activities or motions that suggest this category
- brand_elements: Visual branding and marketing elements

Only return the JSON, no other text.
"""

# Validation prompt for checking object-category relationships
VALIDATION_PROMPT = """
Given this list of detected objects and the predicted category, assess how well they align.

Category: {category}
Detected Objects: {objects}

Consider:
1. How strongly do these objects indicate this category?
2. Are there any contradictory objects?
3. What confidence level is appropriate?

Return a JSON with:
- confidence_score: 0-1 score of category match
- supporting_objects: List of objects supporting this category
- contradicting_objects: List of objects suggesting different categories
- suggested_alternate: Alternative category if confidence is low
"""

class CategoryObjectMapper:
    """Manages category-specific object detection mappings"""
    
    def __init__(self, cache_file: str = "category_objects.json"):
        """
        Initialize with optional cache file
        
        Args:
            cache_file: Path to cache JSON file
        """
        self.cache_file = cache_file
        self.cache = self._load_cache()
        self.client = OpenAI()
        
    def _load_cache(self) -> Dict[str, Any]:
        """Load existing mappings from cache"""
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                print(f"Error loading cache: {e}")
        return {}
        
    def _save_cache(self) -> None:
        """Save current mappings to cache"""
        try:
            with open(self.cache_file, 'w') as f:
                json.dump(self.cache, f, indent=2)
        except Exception as e:
            print(f"Error saving cache: {e}")
            
    def _generate_category_objects(self, category: str) -> Dict[str, Any]:
        """
        Generate object mappings for a category using LLM
        
        Args:
            category: Category to generate objects for
            
        Returns:
            Dictionary containing object mappings
        """
        try:
            prompt = CATEGORY_OBJECTS_PROMPT.format(category=category)
            
            response = self.client.chat.completions.create(
                model="gpt-4",
                messages=[
                    {"role": "system", "content": "You are an expert in advertising and visual content analysis."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7
            )
            
            result = response.choices[0].message.content
            return json.loads(result)
            
        except Exception as e:
            print(f"Error generating objects for {category}: {e}")
            return {}
            
    def get_category_objects(self, category: str, refresh: bool = False) -> Dict[str, Any]:
        """
        Get object mappings for a category, generating if needed
        
        Args:
            category: Category to get objects for
            refresh: Force refresh from LLM
            
        Returns:
            Dictionary containing object mappings
        """
        if refresh or category not in self.cache:
            mappings = self._generate_category_objects(category)
            if mappings:
                self.cache[category] = mappings
                self._save_cache()
                
        return self.cache.get(category, {})
        
    def validate_category_match(
        self,
        category: str,
        detected_objects: List[str]
    ) -> Dict[str, Any]:
        """
        Validate how well detected objects match a category
        
        Args:
            category: Category to validate
            detected_objects: List of detected objects
            
        Returns:
            Dictionary with confidence score and analysis
        """
        try:
            prompt = VALIDATION_PROMPT.format(
                category=category,
                objects=", ".join(detected_objects)
            )
            
            response = self.client.chat.completions.create(
                model="gpt-4",
                messages=[
                    {"role": "system", "content": "You are an expert in analyzing visual content and advertising categories."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3
            )
            
            result = response.choices[0].message.content
            return json.loads(result)
            
        except Exception as e:
            print(f"Error validating category match: {e}")
            return {
                "confidence_score": 0,
                "supporting_objects": [],
                "contradicting_objects": [],
                "suggested_alternate": None
            }
            
    def get_relevant_objects(self, category: str) -> List[str]:
        """
        Get flat list of relevant objects for detection
        
        Args:
            category: Category to get objects for
            
        Returns:
            List of object names for detection
        """
        mappings = self.get_category_objects(category)
        
        objects = []
        if mappings:
            objects.extend(mappings.get("primary_objects", []))
            objects.extend(mappings.get("secondary_objects", []))
            objects.extend(mappings.get("setting_objects", []))
            
        return list(set(objects))  # Deduplicate

    def update_from_feedback(
        self,
        category: str,
        detected_objects: List[str],
        was_correct: bool
    ) -> None:
        """
        Update mappings based on feedback
        
        Args:
            category: Category that was classified
            detected_objects: Objects that were detected
            was_correct: Whether classification was correct
        """
        try:
            # Get current mappings
            mappings = self.get_category_objects(category)
            
            if was_correct:
                # Add new supporting objects
                for obj in detected_objects:
                    if obj not in mappings["primary_objects"] and \
                       obj not in mappings["secondary_objects"]:
                        mappings["secondary_objects"].append(obj)
            else:
                # Remove misleading objects
                for obj_list in ["primary_objects", "secondary_objects"]:
                    mappings[obj_list] = [
                        obj for obj in mappings[obj_list]
                        if obj not in detected_objects
                    ]
                    
            self.cache[category] = mappings
            self._save_cache()
            
        except Exception as e:
            print(f"Error updating from feedback: {e}")

def main():
    """Example usage"""
    mapper = CategoryObjectMapper()
    
    # Example categories
    categories = [
        "Personal Care & Beauty",
        "Consumer Electronics",
        "Food & Beverage"
    ]
    
    # Generate and print mappings
    for category in categories:
        print(f"\nObjects for {category}:")
        mappings = mapper.get_category_objects(category)
        print(json.dumps(mappings, indent=2))
        
        # Get detection objects
        objects = mapper.get_relevant_objects(category)
        print(f"\nDetection objects for {category}:")
        print(objects)
        
if __name__ == "__main__":
    main()