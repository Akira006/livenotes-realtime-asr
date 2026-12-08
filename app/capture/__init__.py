"""Audio capture layer (P1): MicSource, LoopbackSource (WASAPI), FileSource.

Semua sumber mengimplementasikan protocol yang sama supaya pipeline di belakangnya
tidak perlu tahu audio datang dari mic, loopback, atau file simulasi.
"""
