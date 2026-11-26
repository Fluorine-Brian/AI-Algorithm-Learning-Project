def huiwen(s):
    return s == s[::-1]

def huiwen2(s):
    left, right = 0, len(s) - 1
    while left < right:
        if s[left] != s[right]:
            return False
        left += 1
        right -= 1
    return True

def window(seq):
    char_set = set()
    max_len = 0
    left, right = 0
    