from enum import Enum, unique

@unique
class Modality(Enum):
    """Enumerator for available modalities in ambr.

    List of modalities: 
        BCT  : Breast CT
        CBCT : Conebeam CT
        CT   : Computed Tomography
        DBT  : Digital Breast Tomosynthesis
        DM   : Digital Mammography
        PBCT : Parallel beam CT
    """
    BCT  = (1, True) # Breast CT
    CBCT = (2, True) # Conebeam CT
    CT   = (3, False)# Computed Tomography
    DBT  = (4, True) # Digital Breast Tomosynthesis
    DM   = (5, True) # Digital Mammography
    PBCT = (6, True) # Parallel beam CT

    def __init__(self, id, has_flat_detector):
        self.has_flat_detector = has_flat_detector

def create_from_string(modality_string: str) -> Modality:
    """Create Modality instance from input string."""
    for a_modality in list(Modality):
        if modality_string.upper() == a_modality.name: return a_modality
    raise ValueError("Modality {} is not known.".format(modality_string))

__all__ = ['Modality']
