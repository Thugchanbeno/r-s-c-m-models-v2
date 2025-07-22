"""
Test scoring utilities
"""
import sys
import os

# Add src to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def test_scoring():
    """Test scoring utilities"""
    try:
        from src.utils.mongodb_client import get_database
        from src.core.enhanced_skill_extractor import EnhancedSkillExtractor
        from src.core.scoring_utils import calculate_skill_match, calculate_growth_opportunity
        from src.core.skill_gap_analyzer import identify_skill_gaps
        
        print("Testing scoring utilities...")
        
        db = get_database()
        extractor = EnhancedSkillExtractor(db)
        
        # Get sample data
        sample_user = db.users.find_one()
        sample_project = db.projects.find_one({"requiredSkills": {"$exists": True, "$ne": []}})
        
        if not sample_user or not sample_project:
            print("❌ Need sample user and project data")
            return False
        
        # Get user skills
        user_skills = list(db.userskills.find({"userId": sample_user["_id"]}))
        required_skills = sample_project.get("requiredSkills", [])
        
        print(f"Testing with user: {sample_user.get('name', 'Unknown')}")
        print(f"Testing with project: {sample_project.get('name', 'Unknown')}")
        print(f"User has {len(user_skills)} skills")
        print(f"Project requires {len(required_skills)} skills")
        
        # Test skill matching
        skill_match, confidence = calculate_skill_match(
            user_skills, required_skills, extractor.similarity_matrix, return_confidence=True
        )
        print(f"✓ Skill match: {skill_match:.3f} (confidence: {confidence:.3f})")
        
        # Test growth opportunity
        growth_score, growth_confidence = calculate_growth_opportunity(
            user_skills, required_skills, extractor.similarity_matrix, return_confidence=True
        )
        print(f"✓ Growth opportunity: {growth_score:.3f} (confidence: {growth_confidence:.3f})")
        
        # Test skill gap analysis
        gaps = identify_skill_gaps(user_skills, required_skills, extractor.similarity_matrix, extractor.skills_list)
        print(f"✓ Identified {len(gaps)} skill gaps")
        
        for gap in gaps[:3]:  # Show first 3 gaps
            print(f"  - {gap['skillName']} ({gap['gapType']}) - Priority: {gap['priority']}")
        
        print("\n🎉 Scoring utilities are working!")
        return True
        
    except Exception as e:
        print(f"❌ Error testing scoring: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_scoring()