from typing import TypedDict    # just like a dictionary but with type hints but no validation

class Person(TypedDict):

    name: str
    age: int

new_person: Person = {'name':'ritesh', 'age':'21'}

print(new_person)